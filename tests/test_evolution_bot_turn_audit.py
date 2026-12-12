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

from wechat_agent.rsi.diagnosis import (
    EvolutionDraftStore,
    collect_anonymized_signal_bundles,
    run_diagnosis_batch,
    sanitize_for_llm,
)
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
    account_id: str = "",
    mentioned_user_ids_json: str = "[]",
) -> None:
    conn.execute(
        """
        INSERT INTO normalized_messages (
            event_id, account_id, scope_id, sender_id, sender_name, is_bot, msg_type,
            content, media_id, media_path, mentioned_user_ids_json, source_time, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, 'text', ?, ?, ?, ?, ?, ?)
        """,
        (
            event_id,
            account_id,
            scope_id,
            sender_id,
            sender_name,
            is_bot,
            content,
            media_id,
            media_path,
            mentioned_user_ids_json,
            source_time,
            source_time,
        ),
    )


def _seed_turn(
    conn: Any,
    *,
    scope_id: str,
    tag: str,
    text: str,
    ts: float = 1000.0,
    reply_text: str = "好的，我来处理这件事。",
) -> None:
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
        content=reply_text,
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


def test_non_empty_but_all_invalid_drafts_do_not_advance_or_ack_sources(tmp_path: Path) -> None:
    db = _make_db(tmp_path)
    try:
        with db.transaction() as conn:
            _seed_turn(conn, scope_id=SCOPE_A, tag="a", text="看看这个")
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
                            {"classification": "L9_INVALID", "title": "", "summary": ""},
                            {"classification": "L2_BUG", "title": "", "summary": "无标题应被丢弃"},
                            "not-a-dict",
                        ],
                        "ignored_signal_ids": [],
                        "ignored_turn_refs": ["T1"],
                        "l1_notes": [],
                    },
                    ensure_ascii=False,
                )
            )
        ])
        res = run_diagnosis_batch(db, provider, bot_names=(BOT_NICK,))
        assert res["ok"] is False
        assert res["error"] == "no_valid_drafts_persisted"
        assert res["turnsReviewed"] == 0
        assert res["signalsReviewed"] == 0
        assert _watermark(db, SCOPE_A) == 0
        with db.read() as conn:
            reviewed = int(
                conn.execute("SELECT reviewed FROM feedback_events WHERE id = 1").fetchone()["reviewed"]
            )
        assert reviewed == 0
        assert EvolutionDraftStore(db).list_drafts() == []
    finally:
        db.close()


def test_every_source_must_be_referenced_or_explicitly_ignored(tmp_path: Path) -> None:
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

        partial = LLMResponse(
            content=json.dumps(
                {
                    "drafts": [
                        {
                            "fingerprint": "partial-coverage",
                            "classification": "L2_BUG",
                            "title": "只引用了反馈信号",
                            "summary": "遗漏了机器人回合来源",
                            "suspected_files": ["wechat_agent/core/session.py"],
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
        complete = LLMResponse(
            content=json.dumps(
                {
                    "drafts": [
                        {
                            "fingerprint": "partial-coverage",
                            "classification": "L2_BUG",
                            "title": "覆盖全部来源",
                            "summary": "反馈信号与机器人回合都被处理",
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
        provider = _Provider([partial, complete])

        res = run_diagnosis_batch(db, provider, bot_names=(BOT_NICK,))
        assert res["ok"] is False
        assert res["error"] == "incomplete_diagnosis_coverage"
        assert res["turnsReviewed"] == 0
        assert res["signalsReviewed"] == 0
        assert _watermark(db, SCOPE_A) == 0
        with db.read() as conn:
            reviewed = int(
                conn.execute("SELECT reviewed FROM feedback_events WHERE id = 1").fetchone()["reviewed"]
            )
        assert reviewed == 0

        # Retry with complete coverage succeeds and only then acknowledges sources.
        res2 = run_diagnosis_batch(db, provider, bot_names=(BOT_NICK,))
        assert res2["ok"] is True
        assert res2["turnsReviewed"] == 1
        assert res2["signalsReviewed"] == 1
        assert _watermark(db, SCOPE_A) > 0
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
                        "ignored_signal_ids": [1],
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
            _seed_turn(
                conn,
                scope_id=SCOPE_A,
                tag="one",
                text="第一件事",
                ts=100.0,
                reply_text="回答一",
            )
            _seed_turn(
                conn,
                scope_id=SCOPE_A,
                tag="two",
                text="第二件事",
                ts=200.0,
                reply_text="回答二",
            )
            _seed_turn(
                conn,
                scope_id=SCOPE_A,
                tag="three",
                text="第三件事",
                ts=300.0,
                reply_text="回答三",
            )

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

        # Payload-level check: each truncated run still carries BOTH the trigger and
        # the reply of exactly one complete turn (no trigger lost below the watermark).
        expected = [
            ("第一件事", "回答一"),
            ("第二件事", "回答二"),
            ("第三件事", "回答三"),
        ]
        for (trigger_text, reply_text), call in zip(expected, provider.calls):
            payload = json.loads(str(call["messages"][-1]["content"]))
            assert len(payload["bot_turns"]) == 1
            turn = payload["bot_turns"][0]
            assert trigger_text in turn["trigger"]
            assert reply_text in turn["reply"]
            transcript = "\n".join(turn["transcript"])
            assert trigger_text in transcript and reply_text in transcript

        # Fourth run: all turns are past the watermark -> no LLM call.
        res4 = run_diagnosis_batch(
            db, provider, bot_names=(BOT_NICK,), max_turns_per_scope=1
        )
        assert res4["ok"] is True
        assert res4["turnsReviewed"] == 0
        assert len(provider.calls) == 3
    finally:
        db.close()


def test_mentioned_bot_resolves_ids_aliases_and_historical_nicknames(tmp_path: Path) -> None:
    scope_id = "group:audit_id@chatroom"
    scope_alias = "group:audit_alias@chatroom"
    scope_old = "group:audit_old@chatroom"
    db = _make_db(tmp_path)
    try:
        with db.transaction() as conn:
            # 1) Mention resolved only to a bot account id (no literal @nick).
            _insert_msg(
                conn,
                scope_id=scope_id,
                event_id="mid-1",
                sender_id="u2",
                sender_name="真实昵称乙",
                content="帮我看看这个",
                source_time=10.0,
                account_id="wxid_bot_acct",
                mentioned_user_ids_json='["wxid_bot_acct"]',
            )
            # 2) Persona alias mention without the current nickname.
            _insert_msg(
                conn,
                scope_id=scope_alias,
                event_id="alias-1",
                sender_id="u3",
                sender_name="真实昵称丙",
                content="@合成别名 在吗",
                source_time=20.0,
            )
            # 3) Historical bot nickname learned from an older bot reply row.
            _insert_msg(
                conn,
                scope_id=scope_old,
                event_id="oldtrig",
                sender_id="u4",
                sender_name="真实昵称丁",
                content="之前的问题",
                source_time=30.0,
            )
            _insert_msg(
                conn,
                scope_id=scope_old,
                event_id="bot:oldtrig",
                sender_id="bot",
                sender_name="旧助手",
                content="旧昵称时期的回复",
                source_time=31.0,
                is_bot=1,
            )
            _insert_msg(
                conn,
                scope_id=scope_old,
                event_id="oldmention",
                sender_id="u4",
                sender_name="真实昵称丁",
                content="@旧助手 还在吗",
                source_time=32.0,
            )

        def _ignore() -> LLMResponse:
            return LLMResponse(
                content=json.dumps(
                    {"drafts": [], "ignored_turn_refs": ["T1", "T2"], "l1_notes": []}
                )
            )

        provider = _Provider([_ignore(), _ignore(), _ignore()])
        res = run_diagnosis_batch(
            db, provider, bot_names=(BOT_NICK, "合成别名")
        )
        assert res["ok"] is True
        assert res["turnsReviewed"] == 4
        assert len(provider.calls) == 3

        payloads = [
            json.loads(str(c["messages"][-1]["content"])) for c in provider.calls
        ]
        id_payload = next(p for p in payloads if "帮我看看这个" in json.dumps(p, ensure_ascii=False))
        assert "wxid_bot_acct" not in json.dumps(id_payload, ensure_ascii=False)
        alias_payload = next(p for p in payloads if "在吗" in json.dumps(p, ensure_ascii=False))
        assert "[机器人]" in json.dumps(alias_payload, ensure_ascii=False)
        old_payload = next(p for p in payloads if "之前的问题" in json.dumps(p, ensure_ascii=False))
        dumped = json.dumps(old_payload, ensure_ascii=False)
        assert "旧助手" not in dumped
        assert "还在吗" in dumped
        assert "[机器人]" in dumped
    finally:
        db.close()


def test_forgotten_sources_are_excluded_from_triggers_context_and_replies(tmp_path: Path) -> None:
    db = _make_db(tmp_path)
    try:
        with db.transaction() as conn:
            # Forgotten context right before the kept turn must never leak.
            _insert_msg(
                conn,
                scope_id=SCOPE_A,
                event_id="ctx-forgotten",
                sender_id="u9",
                sender_name="真实昵称戊",
                content="FORGOTTEN_CONTEXT_MARKER",
                source_time=90.0,
            )
            _seed_turn(
                conn,
                scope_id=SCOPE_A,
                tag="kept",
                text="KEPT_TRIGGER_MARKER 请帮我看看",
                ts=100.0,
                reply_text="KEPT_REPLY_MARKER",
            )
            _seed_turn(
                conn,
                scope_id=SCOPE_A,
                tag="forgotten",
                text="FORGOTTEN_TRIGGER_MARKER 请帮我看看",
                ts=200.0,
                reply_text="FORGOTTEN_REPLY_MARKER",
            )
            conn.execute(
                "INSERT OR REPLACE INTO forgotten_sources (scope_id, source_event_id, forgotten_at) "
                "VALUES (?, ?, ?)",
                (SCOPE_A, "ctx-forgotten", time.time()),
            )
            conn.execute(
                "INSERT OR REPLACE INTO forgotten_sources (scope_id, source_event_id, forgotten_at) "
                "VALUES (?, ?, ?)",
                (SCOPE_A, "trig-forgotten", time.time()),
            )

        provider = _Provider([
            LLMResponse(
                content=json.dumps(
                    {"drafts": [], "ignored_turn_refs": ["T1"], "l1_notes": []}
                )
            )
        ])
        res = run_diagnosis_batch(db, provider, bot_names=(BOT_NICK,))
        assert res["ok"] is True
        assert res["turnsReviewed"] == 1
        payload = provider.payload()
        assert "KEPT_TRIGGER_MARKER" in payload
        assert "KEPT_REPLY_MARKER" in payload
        assert "FORGOTTEN_TRIGGER_MARKER" not in payload
        assert "FORGOTTEN_REPLY_MARKER" not in payload
        assert "FORGOTTEN_CONTEXT_MARKER" not in payload
    finally:
        db.close()


def test_sanitize_for_llm_covers_unknown_names_paths_and_unknown_query_keys() -> None:
    out = sanitize_for_llm(
        "问问 @李雷 这个 media/private/photo.jpg 和 C:\\Users\\lemon\\Desktop\\a.png "
        "以及 data\\tmp\\clip.mp4，链接 https://e.example/x?foo=SYNTHETICVALUE "
        "和 x-custom-ticket=SYNTHETICKEY123"
    )
    assert "李雷" not in out
    assert "photo.jpg" not in out
    assert "a.png" not in out
    assert "clip.mp4" not in out
    assert "C:\\Users" not in out
    assert "SYNTHETICVALUE" not in out
    assert "SYNTHETICKEY123" not in out
    assert "https://e.example/x" in out

    # A partially known name must not survive as `@[群友]残余名`.
    partial = sanitize_for_llm("问问 @张三丰", runtime_names=("张三",))
    assert "丰" not in partial
    assert "@[成员]" in partial


def test_signal_observed_ops_are_sanitized_before_the_llm(tmp_path: Path) -> None:
    secret = "sk-" + "Q" * 24
    media_path = "media/private/synthetic-photo.jpg"
    db = _make_db(tmp_path)
    try:
        with db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO feedback_events (
                    scope_id, event_id, actor_id, observed_ops_json,
                    signal_kind, signal_note, reviewed, created_at
                ) VALUES (?, 'ops-1', 'u1', ?, 'tool_execution_failure', 'failed_tools:read_url', 0, ?)
                """,
                (
                    SCOPE_A,
                    json.dumps(
                        [
                            {
                                "tool": "read_url",
                                "arg": f"wxid_syntheticops {secret} {media_path} "
                                "https://e.example/x?token=OPSQUERY",
                            }
                        ],
                        ensure_ascii=False,
                    ),
                    time.time(),
                ),
            )

        bundles, _ = collect_anonymized_signal_bundles(db)
        assert len(bundles) == 1
        dumped = json.dumps(bundles, ensure_ascii=False)
        assert "wxid_syntheticops" not in dumped
        assert secret not in dumped
        assert "synthetic-photo" not in dumped
        assert "OPSQUERY" not in dumped
        assert bundles[0]["observed_ops"][0]["tool"] == "read_url"
    finally:
        db.close()


def test_dm_scopes_are_not_audited_and_stay_unreviewed(tmp_path: Path) -> None:
    dm_scope = "dm:synthetic_alice"
    db = _make_db(tmp_path)
    try:
        with db.transaction() as conn:
            _insert_msg(
                conn,
                scope_id=dm_scope,
                event_id="dm-msg",
                sender_id="synthetic_alice",
                sender_name="真实昵称己",
                content="DM_PRIVATE_MARKER 你的时间错了",
                source_time=10.0,
            )
            conn.execute(
                """
                INSERT INTO feedback_events (scope_id, event_id, actor_id, signal_kind, signal_note, reviewed, created_at)
                VALUES (?, 'dm-msg', 'synthetic_alice', 'explicit_bug_report', 'explicit_user_pushback', 0, ?)
                """,
                (dm_scope, time.time()),
            )

        provider = _Provider([])
        res = run_diagnosis_batch(db, provider, bot_names=(BOT_NICK,))
        assert res["ok"] is True
        assert res["signalsReviewed"] == 0
        assert res["turnsReviewed"] == 0
        assert len(provider.calls) == 0
        with db.read() as conn:
            dm_reviewed = int(
                conn.execute(
                    "SELECT reviewed FROM feedback_events WHERE scope_id = ?", (dm_scope,)
                ).fetchone()["reviewed"]
            )
        assert dm_reviewed == 0

        # A group signal still gets audited while the DM signal remains untouched.
        with db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO feedback_events (scope_id, event_id, actor_id, signal_kind, signal_note, reviewed, created_at)
                VALUES (?, 'grp-msg', 'u1', 'explicit_bug_report', 'explicit_user_pushback', 0, ?)
                """,
                (SCOPE_A, time.time()),
            )
        provider2 = _Provider([
            LLMResponse(
                content=json.dumps(
                    {
                        "drafts": [
                            {
                                "fingerprint": "group-only-signal",
                                "classification": "L2_BUG",
                                "title": "仅群聊范围",
                                "summary": "不处理私聊",
                                "suspected_files": ["wechat_agent/core/session.py"],
                                "signal_ids": [2],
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
        res2 = run_diagnosis_batch(db, provider2, bot_names=(BOT_NICK,))
        assert res2["ok"] is True
        assert res2["signalsReviewed"] == 1
        assert len(provider2.calls) == 1
        assert "DM_PRIVATE_MARKER" not in provider2.payload()
        with db.read() as conn:
            dm_reviewed2 = int(
                conn.execute(
                    "SELECT reviewed FROM feedback_events WHERE scope_id = ?", (dm_scope,)
                ).fetchone()["reviewed"]
            )
        assert dm_reviewed2 == 0
    finally:
        db.close()


def test_same_fingerprint_in_two_scopes_stays_separate(tmp_path: Path) -> None:
    db = _make_db(tmp_path)
    try:
        with db.transaction() as conn:
            for scope_id, event_id in ((SCOPE_A, "sig-a"), (SCOPE_B, "sig-b")):
                conn.execute(
                    """
                    INSERT INTO feedback_events (scope_id, event_id, actor_id, signal_kind, signal_note, reviewed, created_at)
                    VALUES (?, ?, 'u1', 'explicit_bug_report', 'explicit_user_pushback', 0, ?)
                    """,
                    (scope_id, event_id, time.time()),
                )

        def _draft(signal_id: int, title: str) -> LLMResponse:
            return LLMResponse(
                content=json.dumps(
                    {
                        "drafts": [
                            {
                                "fingerprint": "shared-cross-scope-fingerprint",
                                "classification": "L2_BUG",
                                "title": title,
                                "summary": "相同指纹但不同群",
                                "suspected_files": ["wechat_agent/core/session.py"],
                                "signal_ids": [signal_id],
                            }
                        ],
                        "ignored_signal_ids": [],
                        "ignored_turn_refs": [],
                        "l1_notes": [],
                    },
                    ensure_ascii=False,
                )
            )

        provider = _Provider([_draft(1, "群A草稿"), _draft(2, "群B草稿")])
        res = run_diagnosis_batch(db, provider, bot_names=(BOT_NICK,))
        assert res["ok"] is True
        assert res["draftsCreated"] == 2
        drafts = EvolutionDraftStore(db).list_drafts()
        assert len(drafts) == 2
        assert all(d.fingerprint == "shared-cross-scope-fingerprint" for d in drafts)
        source_sets = sorted(d.source_signal_ids for d in drafts)
        assert source_sets == [(1,), (2,)]
        assert all(d.source_turn_refs == () for d in drafts)
    finally:
        db.close()


def test_draft_without_provenance_cannot_silently_cover_a_source(tmp_path: Path) -> None:
    db = _make_db(tmp_path)
    try:
        with db.transaction() as conn:
            _seed_turn(conn, scope_id=SCOPE_A, tag="a", text="这个问题怎么处理")

        provider = _Provider([
            LLMResponse(
                content=json.dumps(
                    {
                        "drafts": [
                            {
                                "fingerprint": "no-provenance",
                                "classification": "L2_BUG",
                                "title": "没有来源引用",
                                "summary": "模型忘记列出 signal_ids/turn_refs",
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
        assert res["ok"] is False
        assert res["error"] == "no_valid_drafts_persisted"
        assert res["turnsReviewed"] == 0
        assert _watermark(db, SCOPE_A) == 0
        assert EvolutionDraftStore(db).list_drafts() == []
    finally:
        db.close()


def test_reply_written_after_watermark_still_includes_its_trigger(tmp_path: Path) -> None:
    db = _make_db(tmp_path)
    try:
        with db.transaction() as conn:
            _seed_turn(conn, scope_id=SCOPE_A, tag="old", text="旧回合", ts=100.0)
            # User message is scanned and the watermark advances before the reply lands.
            _insert_msg(
                conn,
                scope_id=SCOPE_A,
                event_id="trig-pending",
                sender_id="u2",
                sender_name="真实昵称乙",
                content=f"@{BOT_NICK} PENDING_TRIGGER_MARKER 请帮我看看",
                source_time=300.0,
            )

        provider = _Provider([
            LLMResponse(
                content=json.dumps(
                    {"drafts": [], "ignored_turn_refs": ["T1", "T2"], "l1_notes": []}
                )
            ),
        ])
        res1 = run_diagnosis_batch(db, provider, bot_names=(BOT_NICK,))
        assert res1["ok"] is True
        wm = _watermark(db, SCOPE_A)
        assert wm > 0

        # The bot reply arrives only after the watermark passed the user message.
        with db.transaction() as conn:
            _insert_msg(
                conn,
                scope_id=SCOPE_A,
                event_id="bot:trig-pending",
                sender_id="bot",
                sender_name=BOT_NICK,
                content="PENDING_REPLY_MARKER",
                source_time=301.0,
                is_bot=1,
            )

        provider2 = _Provider([
            LLMResponse(
                content=json.dumps(
                    {"drafts": [], "ignored_turn_refs": ["T1"], "l1_notes": []}
                )
            )
        ])
        res2 = run_diagnosis_batch(db, provider2, bot_names=(BOT_NICK,))
        assert res2["ok"] is True
        assert res2["turnsReviewed"] == 1
        payload = json.loads(provider2.payload())
        turn = payload["bot_turns"][0]
        assert "PENDING_TRIGGER_MARKER" in turn["trigger"]
        assert "PENDING_REPLY_MARKER" in turn["reply"]
        assert _watermark(db, SCOPE_A) > wm
    finally:
        db.close()
