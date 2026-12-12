"""Issue #9: offline bot-turn audit with per-scope watermarks and double redaction.

Covers bounded first-run lookback, watermark-only incremental scans, fail-closed
watermark advancement, cross-scope isolation, independent source namespaces, and
pre/post-LLM sanitization of both feedback signals and bot reply turns.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Sequence

from wechat_agent.rsi.diagnosis import EvolutionDraftStore, run_diagnosis_batch
from wechat_agent.storage.db import Database
from wechat_agent.types import LLMResponse


SCOPE_A = "group:audit_a@chatroom"
SCOPE_B = "group:audit_b@chatroom"
BOT_NICK = "合成助手"


class _Provider:
    def __init__(self, responses: Sequence[Any] = ()) -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def chat(self, **kwargs: Any) -> LLMResponse:
        self.calls.append(kwargs)
        if not self.responses:
            return LLMResponse(
                content=json.dumps(
                    {
                        "drafts": [],
                        "ignored_signal_ids": [],
                        "ignored_turn_refs": [],
                        "l1_notes": [],
                    }
                )
            )
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def payload(self, index: int = 0) -> str:
        return str(self.calls[index]["messages"][-1]["content"])


def _make_db(tmp_path: Path) -> Database:
    return Database(tmp_path / "data" / "agent.db")


def _insert_msg(
    conn: Any,
    *,
    scope_id: str,
    event_id: str,
    sender_id: str,
    sender_name: str,
    content: str,
    source_time: float,
    is_bot: int = 0,
    media_id: str = "",
    media_path: str = "",
) -> None:
    conn.execute(
        """
        INSERT INTO normalized_messages (
            event_id, scope_id, sender_id, sender_name, is_bot, msg_type, content,
            media_id, media_path, source_time, created_at
        ) VALUES (?, ?, ?, ?, ?, 'text', ?, ?, ?, ?, ?)
        """,
        (
            event_id,
            scope_id,
            sender_id,
            sender_name,
            is_bot,
            content,
            media_id,
            media_path,
            source_time,
            source_time,
        ),
    )


def _seed_turn(conn: Any, *, scope_id: str, tag: str, text: str, ts: float = 1000.0) -> None:
    _insert_msg(
        conn,
        scope_id=scope_id,
        event_id=f"trig-{tag}",
        sender_id="u1",
        sender_name="真实昵称甲",
        content=f"@{BOT_NICK} {text}",
        source_time=ts,
    )
    _insert_msg(
        conn,
        scope_id=scope_id,
        event_id=f"bot:trig-{tag}",
        sender_id="bot",
        sender_name=BOT_NICK,
        content="好的，我来处理这件事。",
        source_time=ts + 1.0,
        is_bot=1,
    )


def _watermark(db: Database, scope_id: str) -> int:
    with db.read() as conn:
        row = conn.execute(
            "SELECT last_message_id FROM diagnosis_watermarks WHERE scope_id = ?",
            (scope_id,),
        ).fetchone()
    return int(row["last_message_id"]) if row is not None else 0


def test_first_run_is_bounded_and_second_run_makes_zero_llm_calls(tmp_path: Path) -> None:
    db = _make_db(tmp_path)
    try:
        with db.transaction() as conn:
            _insert_msg(
                conn,
                scope_id=SCOPE_A,
                event_id="oldest",
                sender_id="u1",
                sender_name="真实昵称甲",
                content="OLDEST_MARKER 很早以前的闲聊",
                source_time=1.0,
            )
            for i in range(2, 61):
                _insert_msg(
                    conn,
                    scope_id=SCOPE_A,
                    event_id=f"old-{i}",
                    sender_id="u1",
                    sender_name="真实昵称甲",
                    content=f"普通闲聊 {i}",
                    source_time=float(i),
                )
            _seed_turn(conn, scope_id=SCOPE_A, tag="a", text="帮我看看这个问题", ts=1000.0)

        provider = _Provider([
            LLMResponse(
                content=json.dumps(
                    {
                        "drafts": [],
                        "ignored_signal_ids": [],
                        "ignored_turn_refs": ["T1"],
                        "l1_notes": [],
                    }
                )
            )
        ])
        res = run_diagnosis_batch(
            db,
            provider,
            first_lookback_messages=10,
            scan_max_messages=50,
            max_turns_per_scope=20,
            bot_names=(BOT_NICK,),
        )
        assert res["ok"] is True
        assert res["turnsReviewed"] == 1
        assert len(provider.calls) == 1

        payload = provider.payload()
        # Bounded recent window: ancient history is never sent.
        assert "OLDEST_MARKER" not in payload
        # No raw identifiers, nicknames, group ids or event ids in the LLM payload.
        assert SCOPE_A not in payload
        assert "audit_a" not in payload
        assert "u1" not in payload
        assert "trig-a" not in payload
        assert "真实昵称甲" not in payload
        assert BOT_NICK not in payload
        assert "bot_turns" in payload

        wm_after_first = _watermark(db, SCOPE_A)
        assert wm_after_first > 0

        # Second run: nothing new -> zero additional LLM calls.
        res2 = run_diagnosis_batch(
            db,
            provider,
            first_lookback_messages=10,
            scan_max_messages=50,
            max_turns_per_scope=20,
            bot_names=(BOT_NICK,),
        )
        assert res2["ok"] is True
        assert res2["turnsReviewed"] == 0
        assert len(provider.calls) == 1
        assert _watermark(db, SCOPE_A) == wm_after_first
    finally:
        db.close()


def test_invalid_json_does_not_advance_watermark_and_retries(tmp_path: Path) -> None:
    db = _make_db(tmp_path)
    try:
        with db.transaction() as conn:
            _seed_turn(conn, scope_id=SCOPE_A, tag="a", text="这个问题怎么处理")

        provider = _Provider([
            LLMResponse(content="这不是 JSON"),
            LLMResponse(
                content=json.dumps(
                    {
                        "drafts": [],
                        "ignored_signal_ids": [],
                        "ignored_turn_refs": ["T1"],
                        "l1_notes": [],
                    }
                )
            ),
        ])
        res1 = run_diagnosis_batch(db, provider, bot_names=(BOT_NICK,))
        assert res1["ok"] is False
        assert res1["error"] == "invalid_diagnosis_json"
        assert _watermark(db, SCOPE_A) == 0
        assert res1["turnsReviewed"] == 0

        res2 = run_diagnosis_batch(db, provider, bot_names=(BOT_NICK,))
        assert res2["ok"] is True
        assert res2["turnsReviewed"] == 1
        assert _watermark(db, SCOPE_A) > 0
        assert len(provider.calls) == 2
    finally:
        db.close()


def test_empty_or_unusable_payload_does_not_advance_watermark(tmp_path: Path) -> None:
    db = _make_db(tmp_path)
    try:
        with db.transaction() as conn:
            _seed_turn(conn, scope_id=SCOPE_A, tag="a", text="看看这个")

        provider = _Provider([
            LLMResponse(content=""),
            LLMResponse(content=json.dumps({"foo": "bar"})),
            LLMResponse(content=json.dumps({"drafts": "not-a-list"})),
        ])
        for expected_error in (
            "invalid_diagnosis_json",
            "unusable_diagnosis_payload",
            "unusable_diagnosis_payload",
        ):
            res = run_diagnosis_batch(db, provider, bot_names=(BOT_NICK,))
            assert res["ok"] is False
            assert res["error"] == expected_error
            assert _watermark(db, SCOPE_A) == 0
        assert len(provider.calls) == 3
    finally:
        db.close()


def test_provider_failure_does_not_advance_watermark(tmp_path: Path) -> None:
    db = _make_db(tmp_path)
    try:
        with db.transaction() as conn:
            _seed_turn(conn, scope_id=SCOPE_A, tag="a", text="看看这个")

        provider = _Provider([RuntimeError("boom")])
        res = run_diagnosis_batch(db, provider, bot_names=(BOT_NICK,))
        assert res["ok"] is False
        assert res["error"] == "provider_error:RuntimeError"
        assert _watermark(db, SCOPE_A) == 0
    finally:
        db.close()


def test_payload_never_mixes_scopes_and_advances_each_watermark(tmp_path: Path) -> None:
    db = _make_db(tmp_path)
    try:
        with db.transaction() as conn:
            _seed_turn(conn, scope_id=SCOPE_A, tag="a", text="A_SCOPE_MARKER 请帮我看看", ts=100.0)
            _seed_turn(conn, scope_id=SCOPE_B, tag="b", text="B_SCOPE_MARKER 请帮我看看", ts=200.0)

        provider = _Provider([
            LLMResponse(content=json.dumps({"drafts": [], "ignored_turn_refs": ["T1"]})),
            LLMResponse(content=json.dumps({"drafts": [], "ignored_turn_refs": ["T1"]})),
        ])
        res = run_diagnosis_batch(db, provider, bot_names=(BOT_NICK,))
        assert res["ok"] is True
        assert res["turnsReviewed"] == 2
        assert len(provider.calls) == 2

        payloads = [provider.payload(0), provider.payload(1)]
        a_payload = next(p for p in payloads if "A_SCOPE_MARKER" in p)
        b_payload = next(p for p in payloads if "B_SCOPE_MARKER" in p)
        assert "B_SCOPE_MARKER" not in a_payload
        assert "A_SCOPE_MARKER" not in b_payload
        for p in payloads:
            assert SCOPE_A not in p and SCOPE_B not in p
        assert _watermark(db, SCOPE_A) > 0
        assert _watermark(db, SCOPE_B) > 0
    finally:
        db.close()


def test_feedback_and_turn_sources_use_independent_namespaces(tmp_path: Path) -> None:
    db = _make_db(tmp_path)
    try:
        with db.transaction() as conn:
            _seed_turn(conn, scope_id=SCOPE_A, tag="a", text="这个问题怎么处理")
            conn.execute(
                """
                INSERT INTO feedback_events (scope_id, event_id, actor_id, signal_kind, signal_note, reviewed, created_at)
                VALUES (?, 'trig-a', 'u1', 'explicit_bug_report', 'explicit_user_pushback', 0, ?)
                """,
                (SCOPE_A, time.time()),
            )

        provider = _Provider([
            LLMResponse(
                content=json.dumps(
                    {
                        "drafts": [
                            {
                                "fingerprint": "mixed-source-draft",
                                "classification": "L2_BUG",
                                "title": "混合来源草稿",
                                "summary": "同时来自反馈信号与机器人回合",
                                "suspected_files": ["wechat_agent/core/session.py"],
                                "signal_ids": [1],
                                "turn_refs": ["T1"],
                            }
                        ],
                        "ignored_signal_ids": [],
                        "ignored_turn_refs": [],
                        "l1_notes": [],
                    },
                    ensure_ascii=False,
                )
            )
        ])
        res = run_diagnosis_batch(db, provider, bot_names=(BOT_NICK,))
        assert res["ok"] is True
        assert res["signalsReviewed"] == 1
        assert res["turnsReviewed"] == 1
        assert res["draftsCreated"] == 1

        draft = EvolutionDraftStore(db).list_drafts()[0]
        assert draft.source_signal_ids == (1,)
        assert len(draft.source_turn_refs) == 1
        turn_ref = draft.source_turn_refs[0]
        assert turn_ref.startswith("turn:")
        assert turn_ref not in ("1", "T1")
        as_dict = draft.to_dict()
        assert as_dict["sourceSignalIds"] == [1]
        assert len(as_dict["sourceTurnRefs"]) == 1

        with db.read() as conn:
            reviewed = int(
                conn.execute("SELECT reviewed FROM feedback_events WHERE id = 1").fetchone()["reviewed"]
            )
        assert reviewed == 1

        # Everything was processed: a repeat run is LLM-free.
        res2 = run_diagnosis_batch(db, provider, bot_names=(BOT_NICK,))
        assert res2["ok"] is True
        assert res2["turnsReviewed"] == 0
        assert len(provider.calls) == 1
    finally:
        db.close()


def test_pre_and_post_llm_redaction_covers_both_sources(tmp_path: Path) -> None:
    secret = "sk-" + "Z" * 24
    wxid = "wxid_" + "syntheticuser12345"
    group_id = "9999999999" + "@chatroom"
    ip = "100.64." + "9.9"
    phone = "138" + "00138000"
    media_token = "SYNTHETIC_PHOTO"
    media_path = f"/srv/app/data/media/{media_token}.jpg"
    url_query = "token=" + "SYNTHETICTOKENVALUE"

    db = _make_db(tmp_path)
    try:
        with db.transaction() as conn:
            conn.execute(
                "INSERT INTO scopes (scope_id, scope_type, conversation_id, display_name, enabled, updated_at) "
                "VALUES (?, 'group', 'audit_a@chatroom', '测试私密群名', 1, ?)",
                (SCOPE_A, time.time()),
            )
            conn.execute(
                "INSERT INTO known_members (scope_id, user_id, display_name, aliases_json, last_seen_at) "
                "VALUES (?, 'u1', '真实昵称甲', '[]', ?)",
                (SCOPE_A, time.time()),
            )
            _insert_msg(
                conn,
                scope_id=SCOPE_A,
                event_id="trig-secret",
                sender_id="u1",
                sender_name="真实昵称甲",
                content=(
                    f"@{BOT_NICK} 你看 {secret} {wxid} {group_id} {ip} {phone} "
                    f"https://example.com/path?{url_query} 图片在 {media_path}"
                ),
                source_time=100.0,
            )
            _insert_msg(
                conn,
                scope_id=SCOPE_A,
                event_id="bot:trig-secret",
                sender_id="bot",
                sender_name=BOT_NICK,
                content=f"我没办法打开 {media_path} ({secret})",
                source_time=101.0,
                is_bot=1,
            )

        provider = _Provider([
            LLMResponse(
                content=json.dumps(
                    {
                        "drafts": [
                            {
                                "fingerprint": "leaky-draft",
                                "classification": "L2_BUG",
                                "title": f"真实昵称甲 在 测试私密群名 的泄漏 {secret}",
                                "summary": f"{wxid} {group_id} {ip} {phone} https://example.com/path?{url_query} {media_path}",
                                "root_cause_hypothesis": f"{media_path} {secret}",
                                "repro_steps": f"访问 {url_query}",
                                "expected_behavior": "不泄漏",
                                "actual_behavior": f"泄漏 {secret}",
                                "suspected_files": ["wechat_agent/core/session.py"],
                                "suggested_test": f"断言 {secret} 不出现",
                                "signal_ids": [],
                                "turn_refs": ["T1"],
                            }
                        ],
                        "ignored_signal_ids": [],
                        "ignored_turn_refs": [],
                        "l1_notes": [f"真实昵称甲 {secret}"],
                    },
                    ensure_ascii=False,
                )
            )
        ])
        res = run_diagnosis_batch(db, provider, bot_names=(BOT_NICK,))
        assert res["ok"] is True

        payload = provider.payload()
        for token in (
            secret,
            wxid,
            group_id,
            ip,
            phone,
            media_token,
            url_query,
            "真实昵称甲",
            "测试私密群名",
            BOT_NICK,
        ):
            assert token not in payload
        assert "https://example.com/path" in payload  # URL kept, query stripped
        assert "[MEDIA]" in payload

        draft = EvolutionDraftStore(db).list_drafts()[0]
        dumped = json.dumps(draft.to_dict(), ensure_ascii=False)
        for token in (
            secret,
            wxid,
            group_id,
            ip,
            phone,
            media_token,
            url_query,
            "真实昵称甲",
            "测试私密群名",
            BOT_NICK,
        ):
            assert token not in dumped
        assert "[REDACTED_KEY]" in dumped
        assert "[MEDIA]" in dumped
        assert all("真实昵称" not in note for note in res["l1Notes"])
    finally:
        db.close()


def test_only_feedback_is_still_processed_with_empty_bot_turns(tmp_path: Path) -> None:
    db = _make_db(tmp_path)
    try:
        with db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO feedback_events (scope_id, event_id, actor_id, signal_kind, signal_note, reviewed, created_at)
                VALUES (?, 'sig-only', 'u1', 'explicit_bug_report', 'explicit_user_pushback', 0, ?)
                """,
                (SCOPE_A, time.time()),
            )
        provider = _Provider([
            LLMResponse(
                content=json.dumps(
                    {
                        "drafts": [
                            {
                                "fingerprint": "feedback-only",
                                "classification": "L2_BUG",
                                "title": "仅反馈来源",
                                "summary": "没有机器人回合时仍能建单",
                                "suspected_files": ["wechat_agent/tools/core_primitives.py"],
                                "signal_ids": [1],
                            }
                        ],
                        "ignored_signal_ids": [],
                        "ignored_turn_refs": [],
                        "l1_notes": [],
                    },
                    ensure_ascii=False,
                )
            )
        ])
        res = run_diagnosis_batch(db, provider, bot_names=(BOT_NICK,))
        assert res["ok"] is True
        assert res["signalsReviewed"] == 1
        assert res["turnsReviewed"] == 0
        assert res["draftsCreated"] == 1
        payload = json.loads(provider.payload())
        assert payload["bot_turns"] == []
    finally:
        db.close()


def test_persistence_failure_does_not_advance_and_retries(
    tmp_path: Path, monkeypatch: Any
) -> None:
    db = _make_db(tmp_path)
    try:
        with db.transaction() as conn:
            _seed_turn(conn, scope_id=SCOPE_A, tag="a", text="这个问题怎么处理")
            conn.execute(
                """
                INSERT INTO feedback_events (scope_id, event_id, actor_id, signal_kind, signal_note, reviewed, created_at)
                VALUES (?, 'trig-a', 'u1', 'explicit_bug_report', 'explicit_user_pushback', 0, ?)
                """,
                (SCOPE_A, time.time()),
            )

        def _boom(*args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("disk_full")

        monkeypatch.setattr(EvolutionDraftStore, "upsert_draft", _boom)
        provider = _Provider([
            LLMResponse(
                content=json.dumps(
                    {
                        "drafts": [
                            {
                                "fingerprint": "persist-fail",
                                "classification": "L2_BUG",
                                "title": "持久化失败",
                                "summary": "应当重试",
                                "suspected_files": ["wechat_agent/core/session.py"],
                                "signal_ids": [1],
                                "turn_refs": ["T1"],
                            }
                        ],
                        "ignored_signal_ids": [],
                        "ignored_turn_refs": [],
                        "l1_notes": [],
                    },
                    ensure_ascii=False,
                )
            ),
            LLMResponse(
                content=json.dumps(
                    {
                        "drafts": [],
                        "ignored_signal_ids": [],
                        "ignored_turn_refs": ["T1"],
                        "l1_notes": [],
                    }
                )
            ),
        ])
        res = run_diagnosis_batch(db, provider, bot_names=(BOT_NICK,))
        assert res["ok"] is False
        assert res["error"] == "persist_error:RuntimeError"
        assert _watermark(db, SCOPE_A) == 0
        with db.read() as conn:
            reviewed = int(
                conn.execute("SELECT reviewed FROM feedback_events WHERE id = 1").fetchone()["reviewed"]
            )
        assert reviewed == 0

        # Transient failure fixed -> exactly the same batch is retried successfully.
        monkeypatch.undo()
        res2 = run_diagnosis_batch(db, provider, bot_names=(BOT_NICK,))
        assert res2["ok"] is True
        assert res2["signalsReviewed"] == 1
        assert res2["turnsReviewed"] == 1
        assert _watermark(db, SCOPE_A) > 0
    finally:
        db.close()


def test_turn_cap_truncation_never_skips_unaudited_turns(tmp_path: Path) -> None:
    db = _make_db(tmp_path)
    try:
        with db.transaction() as conn:
            _seed_turn(conn, scope_id=SCOPE_A, tag="one", text="第一件事", ts=100.0)
            _seed_turn(conn, scope_id=SCOPE_A, tag="two", text="第二件事", ts=200.0)
            _seed_turn(conn, scope_id=SCOPE_A, tag="three", text="第三件事", ts=300.0)

        def _ignored() -> LLMResponse:
            return LLMResponse(
                content=json.dumps(
                    {"drafts": [], "ignored_turn_refs": ["T1"], "l1_notes": []}
                )
            )

        provider = _Provider([_ignored(), _ignored(), _ignored()])
        seen_marks: list[int] = []
        for _ in range(3):
            res = run_diagnosis_batch(
                db, provider, bot_names=(BOT_NICK,), max_turns_per_scope=1
            )
            assert res["ok"] is True
            assert res["turnsReviewed"] == 1
            seen_marks.append(_watermark(db, SCOPE_A))
            time.sleep(0.002)

        assert len(provider.calls) == 3
        assert seen_marks == sorted(seen_marks)
        assert len(set(seen_marks)) == 3

        # Fourth run: all turns are past the watermark -> no LLM call.
        res4 = run_diagnosis_batch(
            db, provider, bot_names=(BOT_NICK,), max_turns_per_scope=1
        )
        assert res4["ok"] is True
        assert res4["turnsReviewed"] == 0
        assert len(provider.calls) == 3
    finally:
        db.close()
