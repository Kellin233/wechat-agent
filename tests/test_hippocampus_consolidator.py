"""Offline P2.1 hippocampus consolidation, redaction, forget tombstones, hot context, scheduler."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any, Sequence

import pytest

from wechat_agent.config import AgentConfig
from wechat_agent.core.scheduler import BackgroundScheduler
from wechat_agent.core.session import SessionRuntime
from wechat_agent.core.tools import ToolRegistry
from wechat_agent.memory.consolidator import run_memory_consolidation
from wechat_agent.memory.context import ContextBuilder, ContextSection
from wechat_agent.memory.hot_context import build_hot_memory_section
from wechat_agent.memory.service import ScopedHistory, ScopedMemory
from wechat_agent.storage.db import Database
from wechat_agent.tools.all import register_all_tools
from wechat_agent.types import Actor, InboundEvent, LLMResponse, Scope

REPO_ROOT = Path(__file__).resolve().parent.parent
G1 = "group:g1@chatroom"
G2 = "group:g2@chatroom"
# Built at runtime so the repo privacy scanner does not see a literal real-format token,
# while redaction still receives genuine key/wxid/chatroom/Tailscale formats.
SECRET_KEY = "sk-" + "SYNTHETIC1234567890abcdef"
SECRET_WXID = "wxid_" + "syntheticuser12345"
SECRET_GROUP = "9999999999" + "@chatroom"
SECRET_IP = "100.64." + "9.9"
SECRET_PHONE = "13800138000"
SENSITIVE = (SECRET_KEY, SECRET_WXID, SECRET_GROUP, SECRET_IP, SECRET_PHONE)


class ScriptedProvider:
    def __init__(self, responses: Sequence[Any] = ()) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def chat(
        self,
        *,
        instructions: str,
        messages: Sequence[dict[str, Any]],
        tools: Sequence[dict[str, Any]] = (),
        timeout_s: float = 40.0,
        session_key: str = "",
    ) -> LLMResponse:
        self.calls.append(
            {
                "instructions": instructions,
                "messages": list(messages),
                "tools": list(tools),
                "session_key": session_key,
            }
        )
        if not self._responses:
            return LLMResponse(content="{}")
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item if isinstance(item, LLMResponse) else LLMResponse(content=str(item))


class BlockingProvider:
    """Provider that blocks inside `chat` so tests can commit /forget or stop concurrently."""

    def __init__(self, content: str, started: threading.Event, release: threading.Event) -> None:
        self.content = content
        self.started = started
        self.release = release
        self.calls: list[dict[str, Any]] = []

    def chat(
        self,
        *,
        instructions: str,
        messages: Sequence[dict[str, Any]],
        tools: Sequence[dict[str, Any]] = (),
        timeout_s: float = 40.0,
        session_key: str = "",
    ) -> LLMResponse:
        self.calls.append(
            {
                "instructions": instructions,
                "messages": list(messages),
                "tools": list(tools),
                "session_key": session_key,
            }
        )
        self.started.set()
        self.release.wait(timeout=5.0)
        return LLMResponse(content=self.content)


def _insert_msg(
    db: Database,
    *,
    scope_id: str,
    event_id: str,
    sender_id: str,
    sender_name: str,
    content: str,
    is_bot: int = 0,
    source_time: float = 1000.0,
) -> int:
    with db.transaction() as conn:
        cur = conn.execute(
            """
            INSERT INTO normalized_messages
                (event_id, scope_id, sender_id, sender_name, is_bot, msg_type, content, source_time, created_at)
            VALUES (?, ?, ?, ?, ?, 'text', ?, ?, ?)
            """,
            (event_id, scope_id, sender_id, sender_name, is_bot, content, source_time, source_time),
        )
        return int(cur.lastrowid)


def _payload(
    *,
    summary: str = "",
    profiles: Sequence[dict[str, Any]] = (),
    styles: Sequence[dict[str, Any]] = (),
    sources: Sequence[str] = (),
) -> str:
    body: dict[str, Any] = {"episode": None, "profiles": list(profiles), "styles": list(styles)}
    if summary:
        body["episode"] = {"summary": summary, "source_event_ids": list(sources)}
    return json.dumps(body, ensure_ascii=False)


def _make_runtime(
    tmp_path: Path,
    provider: ScriptedProvider | None = None,
    **overrides: Any,
) -> tuple[SessionRuntime, ScriptedProvider]:
    pdir = tmp_path / "personas"
    pdir.mkdir(parents=True, exist_ok=True)
    (pdir / "assistant.md").write_text("---\nname: 小助手\n---\n你是测试助手。", encoding="utf-8")
    cfg = AgentConfig(
        data_dir=tmp_path / "data",
        personas_dir=pdir,
        admin_user_id="wxid_admin",
        group_cooldown_s=0.0,
        group_hourly_cap=0,
        output_dedup_window_s=0.0,
        consolidation_interval_s=0.001,
        **overrides,
    )
    db = Database(cfg.db_path)
    prov = provider or ScriptedProvider()
    reg = ToolRegistry()
    register_all_tools(reg, config=cfg)
    rt = SessionRuntime(config=cfg, db=db, provider=prov, registry=reg)
    rt.sync_heartbeat(startup=False, self_nick="测试助手")
    return rt, prov


def _asset_text(db: Database, scope_id: str) -> str:
    with db.read() as conn:
        chunks: list[str] = []
        for row in conn.execute(
            "SELECT summary FROM episode_summaries WHERE scope_id = ?", (scope_id,)
        ).fetchall():
            chunks.append(str(row["summary"]))
        for row in conn.execute(
            "SELECT display_name, profile_text FROM member_profiles WHERE scope_id = ?",
            (scope_id,),
        ).fetchall():
            chunks.append(str(row["display_name"]))
            chunks.append(str(row["profile_text"]))
        for row in conn.execute(
            "SELECT situation, style FROM expression_styles WHERE scope_id = ?", (scope_id,)
        ).fetchall():
            chunks.append(str(row["situation"]))
            chunks.append(str(row["style"]))
    return "\n".join(chunks)


def _make_scope(db: Database, scope_id: str, conversation_id: str) -> Scope:
    scope = Scope("group", scope_id, conversation_id, display_name="合成测试群")
    with db.transaction() as conn:
        conn.execute(
            "INSERT OR IGNORE INTO scopes (scope_id, scope_type, conversation_id, display_name, updated_at) VALUES (?, 'group', ?, '合成测试群', ?)",
            (scope_id, conversation_id, 1000.0),
        )
    return scope


def test_schema_consolidation_and_watermark_are_idempotent(tmp_path: Path) -> None:
    db_path = tmp_path / "agent.db"
    db = Database(db_path)
    with db.read() as conn:
        tables = {str(r[0]) for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {
        "episode_summaries",
        "member_profiles",
        "expression_styles",
        "consolidation_watermarks",
        "derived_sources",
    } <= tables

    _insert_msg(db, scope_id=G1, event_id="evt-1", sender_id="u1", sender_name="合成测试用户 A", content="今天去爬山")
    _insert_msg(db, scope_id=G1, event_id="evt-2", sender_id="u2", sender_name="合成测试用户 B", content="我也想爬山")
    provider = ScriptedProvider(
        [
            _payload(
                summary="两人约好周末一起爬山",
                profiles=[
                    {
                        "subject": "UserA",
                        "display_name": "A",
                        "profile_text": "喜欢户外爬山",
                        "familiarity": 2,
                        "source_event_ids": ["E1"],
                    }
                ],
                styles=[
                    {"situation": "约活动", "style": "短句直接约时间", "source_event_ids": ["E1", "E2"]}
                ],
                sources=["E1", "E2"],
            )
        ]
    )
    res = run_memory_consolidation(
        db, provider, G1, max_messages=20, max_chars=4000, timeout_s=5.0
    )
    assert res["ok"] is True
    assert res["processed"] == 2 and res["llm_calls"] == 1
    assert res["watermark"] == 2

    prompt = json.dumps(provider.calls[0]["messages"], ensure_ascii=False)
    assert "[E1]" in prompt and "evt-1" not in prompt
    assert provider.calls[0]["session_key"] == "consolidation"

    with db.read() as conn:
        assert conn.execute("SELECT COUNT(*) FROM episode_summaries WHERE scope_id = ?", (G1,)).fetchone()[0] == 1
        profile = conn.execute("SELECT * FROM member_profiles WHERE scope_id = ?", (G1,)).fetchone()
        assert profile["subject_id"] == "u1" and "爬山" in profile["profile_text"]
        assert conn.execute("SELECT COUNT(*) FROM expression_styles WHERE scope_id = ?", (G1,)).fetchone()[0] == 1
        # episode(2) + profile(1) + style(2) distinct (asset, source) links.
        assert conn.execute("SELECT COUNT(*) FROM derived_sources WHERE scope_id = ?", (G1,)).fetchone()[0] == 5
        wm = conn.execute("SELECT last_message_id FROM consolidation_watermarks WHERE scope_id = ?", (G1,)).fetchone()
        assert wm["last_message_id"] == 2

    # Second run with no new messages: zero LLM calls, watermark unchanged, no new rows.
    provider2 = ScriptedProvider([])
    res2 = run_memory_consolidation(
        db, provider2, G1, max_messages=20, max_chars=4000, timeout_s=5.0
    )
    assert res2["ok"] is True and res2["processed"] == 0 and res2["llm_calls"] == 0
    assert provider2.calls == []
    with db.read() as conn:
        assert conn.execute("SELECT last_message_id FROM consolidation_watermarks WHERE scope_id = ?", (G1,)).fetchone()[0] == 2
        assert conn.execute("SELECT COUNT(*) FROM episode_summaries WHERE scope_id = ?", (G1,)).fetchone()[0] == 1

    db.close()
    db2 = Database(db_path)
    with db2.read() as conn:
        assert conn.execute("SELECT COUNT(*) FROM episode_summaries WHERE scope_id = ?", (G1,)).fetchone()[0] == 1
    db2.close()


def test_consolidation_is_strictly_scope_isolated(tmp_path: Path) -> None:
    db = Database(tmp_path / "agent.db")
    # Same sender id and same message shape in two different groups.
    _insert_msg(db, scope_id=G1, event_id="a1", sender_id="u_shared", sender_name="合成测试用户 A", content="A 群聊咖啡")
    _insert_msg(db, scope_id=G2, event_id="b1", sender_id="u_shared", sender_name="合成测试用户 A", content="B 群聊清茶")
    provider = ScriptedProvider(
        [
            _payload(
                summary="A 群聊咖啡",
                profiles=[{"subject": "UserA", "profile_text": "A 群喜欢咖啡", "source_event_ids": ["E1"]}],
                sources=["E1"],
            ),
            _payload(
                summary="B 群聊清茶",
                profiles=[{"subject": "UserA", "profile_text": "B 群喜欢清茶", "source_event_ids": ["E1"]}],
                sources=["E1"],
            ),
        ]
    )
    assert run_memory_consolidation(db, provider, G1, max_messages=20, max_chars=4000, timeout_s=5)["ok"]
    assert run_memory_consolidation(db, provider, G2, max_messages=20, max_chars=4000, timeout_s=5)["ok"]

    with db.read() as conn:
        p1 = conn.execute("SELECT profile_text FROM member_profiles WHERE scope_id = ? AND subject_id = 'u_shared'", (G1,)).fetchone()
        p2 = conn.execute("SELECT profile_text FROM member_profiles WHERE scope_id = ? AND subject_id = 'u_shared'", (G2,)).fetchone()
        assert p1["profile_text"] == "A 群喜欢咖啡"
        assert p2["profile_text"] == "B 群喜欢清茶"

    hot1 = build_hot_memory_section(db, G1, "u_shared", "咖啡")
    hot2 = build_hot_memory_section(db, G2, "u_shared", "清茶")
    assert hot1 is not None and "咖啡" in hot1.content and "清茶" not in hot1.content
    assert hot2 is not None and "清茶" in hot2.content and "咖啡" not in hot2.content

    # Prompt text never contains raw group ids, account ids, or raw event ids.
    prompt = json.dumps(provider.calls[0]["messages"], ensure_ascii=False)
    assert "g1@chatroom" not in prompt and "u_shared" not in prompt
    assert "a1" not in prompt
    assert "UserA" in prompt and "[E1]" in prompt
    assert all(call["session_key"] == "consolidation" for call in provider.calls)
    db.close()


def test_consolidation_redacts_sensitive_content_in_prompt_and_assets(tmp_path: Path) -> None:
    db = Database(tmp_path / "agent.db")
    _make_scope(db, G1, "g1@chatroom")
    with db.transaction() as conn:
        conn.execute(
            "INSERT INTO known_members (scope_id, user_id, display_name, aliases_json, last_seen_at) VALUES (?, 'u1', '合成测试用户 A', '[]', 1000)",
            (G1,),
        )
    raw = (
        f"密钥 {SECRET_KEY} 账号 {SECRET_WXID} 群 {SECRET_GROUP} "
        f"IP {SECRET_IP} 电话 {SECRET_PHONE} 昵称 合成测试用户 A"
    )
    _insert_msg(db, scope_id=G1, event_id="evt-secret-1", sender_id="u1", sender_name="合成测试用户 A", content=raw)

    leaky = (
        f"泄露 {SECRET_KEY} {SECRET_WXID} {SECRET_GROUP} {SECRET_IP} "
        f"{SECRET_PHONE} 合成测试用户 A"
    )
    provider = ScriptedProvider(
        [
            _payload(
                summary=leaky,
                profiles=[
                    {
                        "subject": "UserA",
                        "display_name": "合成测试用户 A",
                        "profile_text": leaky,
                        "source_event_ids": ["E1"],
                    }
                ],
                styles=[{"situation": "合成情境", "style": leaky, "source_event_ids": ["E1"]}],
                sources=["E1"],
            )
        ]
    )
    res = run_memory_consolidation(db, provider, G1, max_messages=20, max_chars=4000, timeout_s=5)
    assert res["ok"] is True

    prompt = json.dumps(provider.calls[0]["messages"], ensure_ascii=False)
    for value in SENSITIVE:
        assert value not in prompt
        assert value not in provider.calls[0]["instructions"]
    assert "合成测试用户 A" not in prompt
    assert "evt-secret-1" not in prompt
    for marker in ("[REDACTED_KEY]", "[REDACTED_WXID]", "[REDACTED_GROUP]", "[REDACTED_IP]", "[REDACTED_PHONE]", "[群友]"):
        assert marker in prompt
    assert provider.calls[0]["session_key"] == "consolidation"

    assets = _asset_text(db, G1)
    for value in SENSITIVE:
        assert value not in assets
    for marker in ("[REDACTED_KEY]", "[REDACTED_WXID]", "[REDACTED_GROUP]", "[REDACTED_IP]", "[REDACTED_PHONE]"):
        assert marker in assets

    hot = build_hot_memory_section(db, G1, "u1", "你好")
    assert hot is not None
    for value in SENSITIVE:
        assert value not in hot.content
    assert "[REDACTED_KEY]" in hot.content
    db.close()


def test_forget_purges_derived_assets_and_blocks_resurrection(tmp_path: Path) -> None:
    db = Database(tmp_path / "agent.db")
    scope = _make_scope(db, G1, "g1@chatroom")
    _insert_msg(db, scope_id=G1, event_id="evt-r1", sender_id="u1", sender_name="合成测试用户 A", content="秘密暗号是蓝莓派")
    provider = ScriptedProvider(
        [
            _payload(
                summary="关于蓝莓派的私密事件",
                profiles=[{"subject": "UserA", "profile_text": "暗号是蓝莓派", "source_event_ids": ["E1"]}],
                styles=[{"situation": "对暗号", "style": "只说蓝莓派", "source_event_ids": ["E1"]}],
                sources=["E1"],
            )
        ]
    )
    assert run_memory_consolidation(db, provider, G1, max_messages=20, max_chars=4000, timeout_s=5)["ok"]

    with db.read() as conn:
        assert conn.execute("SELECT COUNT(*) FROM episode_summaries WHERE scope_id = ?", (G1,)).fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM member_profiles WHERE scope_id = ?", (G1,)).fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM expression_styles WHERE scope_id = ?", (G1,)).fetchone()[0] == 1

    mem = ScopedMemory(db, scope)
    item = mem.add("暗号蓝莓派", subject_id="u1", category="member_trait", source_event_id="evt-r1")
    ok, _ = mem.forget(item.id)
    assert ok

    with db.read() as conn:
        assert conn.execute(
            "SELECT 1 FROM forgotten_sources WHERE scope_id = ? AND source_event_id = 'evt-r1'", (G1,)
        ).fetchone() is not None
        assert conn.execute("SELECT COUNT(*) FROM episode_summaries WHERE scope_id = ?", (G1,)).fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM member_profiles WHERE scope_id = ?", (G1,)).fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM expression_styles WHERE scope_id = ?", (G1,)).fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM derived_sources WHERE scope_id = ?", (G1,)).fetchone()[0] == 0

    # Even if the watermark is rolled back, the forgotten source must never enter the prompt.
    with db.transaction() as conn:
        conn.execute("UPDATE consolidation_watermarks SET last_message_id = 0 WHERE scope_id = ?", (G1,))
    _insert_msg(db, scope_id=G1, event_id="evt-r2", sender_id="u2", sender_name="合成测试用户 B", content="新来源公开内容")
    provider2 = ScriptedProvider(
        [
            _payload(
                summary="新的公开事件",
                profiles=[
                    {
                        "subject": "UserA",
                        "profile_text": "新画像公开内容",
                        "source_event_ids": ["E1", "evt-r1"],
                    }
                ],
                sources=["E1", "evt-r1"],
            )
        ]
    )
    res = run_memory_consolidation(db, provider2, G1, max_messages=20, max_chars=4000, timeout_s=5)
    assert res["ok"]
    prompt = json.dumps(provider2.calls[0]["messages"], ensure_ascii=False)
    assert "蓝莓派" not in prompt and "秘密暗号" not in prompt
    assert "新来源公开内容" in prompt

    with db.read() as conn:
        derived = {str(r["source_event_id"]) for r in conn.execute("SELECT source_event_id FROM derived_sources WHERE scope_id = ?", (G1,))}
        assert derived == {"evt-r2"}
        episode = conn.execute("SELECT source_event_ids_json FROM episode_summaries WHERE scope_id = ?", (G1,)).fetchone()
        assert "evt-r1" not in str(episode["source_event_ids_json"])
        profile = conn.execute("SELECT profile_text FROM member_profiles WHERE scope_id = ?", (G1,)).fetchone()
        assert profile["profile_text"] == "新画像公开内容"
    db.close()


def test_concurrent_forget_during_provider_call_prevents_resurrection(tmp_path: Path) -> None:
    db = Database(tmp_path / "agent.db")
    scope = _make_scope(db, G1, "g1@chatroom")
    _insert_msg(db, scope_id=G1, event_id="evt-1", sender_id="u1", sender_name="合成测试用户 A", content="秘密暗号蓝莓派")
    _insert_msg(db, scope_id=G1, event_id="evt-2", sender_id="u2", sender_name="合成测试用户 B", content="公开内容")
    mem = ScopedMemory(db, scope)
    item = mem.add("暗号蓝莓派", subject_id="u1", category="member_trait", source_event_id="evt-1")

    started = threading.Event()
    release = threading.Event()
    content = _payload(
        summary="合并摘要",
        profiles=[{"subject": "UserA", "profile_text": "合并画像", "source_event_ids": ["E1", "E2"]}],
        sources=["E1", "E2"],
    )
    provider = BlockingProvider(content, started, release)
    result: dict[str, Any] = {}

    def _run() -> None:
        result.update(
            run_memory_consolidation(db, provider, G1, max_messages=20, max_chars=4000, timeout_s=5)
        )

    worker = threading.Thread(target=_run)
    worker.start()
    assert started.wait(timeout=2.0)
    ok, _ = mem.forget(item.id)
    assert ok
    release.set()
    worker.join(timeout=5.0)
    assert not worker.is_alive()

    assert result["ok"] is False and result["reason"] == "source_forgotten"
    with db.read() as conn:
        for table in ("episode_summaries", "member_profiles", "expression_styles", "derived_sources"):
            assert conn.execute(f"SELECT COUNT(*) FROM {table} WHERE scope_id = ?", (G1,)).fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM consolidation_watermarks WHERE scope_id = ?", (G1,)).fetchone()[0] == 0

    # Retry sees only evt-2 (evt-1 is filtered by the tombstone) and succeeds cleanly.
    retry = ScriptedProvider([_payload(summary="公开摘要", sources=["E1"])])
    res2 = run_memory_consolidation(db, retry, G1, max_messages=20, max_chars=4000, timeout_s=5)
    assert res2["ok"] is True and res2["watermark"] == 2
    prompt2 = json.dumps(retry.calls[0]["messages"], ensure_ascii=False)
    assert "蓝莓派" not in prompt2 and "公开内容" in prompt2
    with db.read() as conn:
        derived = {str(r["source_event_id"]) for r in conn.execute("SELECT source_event_id FROM derived_sources WHERE scope_id = ?", (G1,))}
        assert derived == {"evt-2"}
    db.close()


def test_profile_update_relinks_sources_and_keeps_cumulative_text(tmp_path: Path) -> None:
    db = Database(tmp_path / "agent.db")
    scope = _make_scope(db, G1, "g1@chatroom")
    _insert_msg(db, scope_id=G1, event_id="evt-a", sender_id="u1", sender_name="合成测试用户 A", content="甲")
    first = ScriptedProvider(
        [
            _payload(
                profiles=[{"subject": "UserA", "profile_text": "喜欢咖啡", "source_event_ids": ["E1"]}],
                styles=[{"situation": "聊饮料", "style": "用短句", "source_event_ids": ["E1"]}],
            )
        ]
    )
    assert run_memory_consolidation(db, first, G1, max_messages=20, max_chars=4000, timeout_s=5)["ok"]

    _insert_msg(db, scope_id=G1, event_id="evt-b", sender_id="u1", sender_name="合成测试用户 A", content="乙")
    second = ScriptedProvider(
        [
            _payload(
                profiles=[{"subject": "UserA", "profile_text": "喜欢清茶", "source_event_ids": ["E1"]}],
                styles=[{"situation": "聊饮料", "style": "用短句", "source_event_ids": ["E1"]}],
            )
        ]
    )
    assert run_memory_consolidation(db, second, G1, max_messages=20, max_chars=4000, timeout_s=5)["ok"]

    with db.read() as conn:
        profile = conn.execute("SELECT profile_text FROM member_profiles WHERE scope_id = ? AND subject_id = 'u1'", (G1,)).fetchone()
        assert "咖啡" in profile["profile_text"] and "清茶" in profile["profile_text"]
        links = {
            str(r["source_event_id"])
            for r in conn.execute(
                "SELECT source_event_id FROM derived_sources WHERE scope_id = ? AND asset_type = 'profile' AND asset_id = 'u1'",
                (G1,),
            )
        }
        assert links == {"evt-b"}
        style_links = {
            str(r["source_event_id"])
            for r in conn.execute(
                "SELECT source_event_id FROM derived_sources WHERE scope_id = ? AND asset_type = 'style'",
                (G1,),
            )
        }
        assert style_links == {"evt-b"}

    # Updating relinked the profile, so forgetting the old source must not delete it.
    mem = ScopedMemory(db, scope)
    item = mem.add("旧画像来源", subject_id="u1", category="member_trait", source_event_id="evt-a")
    ok, _ = mem.forget(item.id)
    assert ok
    with db.read() as conn:
        profile = conn.execute("SELECT profile_text FROM member_profiles WHERE scope_id = ? AND subject_id = 'u1'", (G1,)).fetchone()
        assert profile is not None and "清茶" in profile["profile_text"]
        links = {
            str(r["source_event_id"])
            for r in conn.execute(
                "SELECT source_event_id FROM derived_sources WHERE scope_id = ? AND asset_type = 'profile'",
                (G1,),
            )
        }
        assert links == {"evt-b"}
        style = conn.execute(
            "SELECT style FROM expression_styles WHERE scope_id = ?", (G1,)
        ).fetchone()
        assert style is not None and style["style"] == "用短句"
    db.close()


def test_invalid_json_and_provider_failure_fail_closed_without_watermark(tmp_path: Path) -> None:
    db = Database(tmp_path / "agent.db")
    _insert_msg(db, scope_id=G1, event_id="evt-1", sender_id="u1", sender_name="合成测试用户 A", content="你好")

    bad = ScriptedProvider(["this is not json"])
    res = run_memory_consolidation(db, bad, G1, max_messages=20, max_chars=4000, timeout_s=5)
    assert res["ok"] is False and res["reason"] == "invalid_json"
    with db.read() as conn:
        assert conn.execute("SELECT COUNT(*) FROM episode_summaries WHERE scope_id = ?", (G1,)).fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM consolidation_watermarks WHERE scope_id = ?", (G1,)).fetchone()[0] == 0

    boom = ScriptedProvider([RuntimeError("provider down")])
    res2 = run_memory_consolidation(db, boom, G1, max_messages=20, max_chars=4000, timeout_s=5)
    assert res2["ok"] is False and str(res2["reason"]).startswith("provider_error")
    with db.read() as conn:
        assert conn.execute("SELECT COUNT(*) FROM episode_summaries WHERE scope_id = ?", (G1,)).fetchone()[0] == 0

    good = ScriptedProvider([_payload(summary="重试成功", sources=["E1"])])
    res3 = run_memory_consolidation(db, good, G1, max_messages=20, max_chars=4000, timeout_s=5)
    assert res3["ok"] is True
    with db.read() as conn:
        assert conn.execute("SELECT COUNT(*) FROM episode_summaries WHERE scope_id = ?", (G1,)).fetchone()[0] == 1
        assert conn.execute("SELECT last_message_id FROM consolidation_watermarks WHERE scope_id = ?", (G1,)).fetchone()[0] == 1
    db.close()


def test_empty_or_incomplete_payload_fails_closed_without_watermark(tmp_path: Path) -> None:
    db = Database(tmp_path / "agent.db")
    _insert_msg(db, scope_id=G1, event_id="evt-1", sender_id="u1", sender_name="合成测试用户 A", content="你好")

    cases = [
        ("{}", "invalid_payload"),
        ('{"episode": null}', "invalid_payload"),
        ('{"episode": null, "profiles": [], "styles": []}', "empty_payload"),
        ('{"episode": {"summary": "x", "source_event_ids": []}, "profiles": [], "styles": []}', "empty_payload"),
        ('{"episode": null, "profiles": [{"subject": "UserA", "profile_text": "x", "source_event_ids": ["EVIL"]}], "styles": []}', "empty_payload"),
    ]
    for content, reason in cases:
        res = run_memory_consolidation(
            db, ScriptedProvider([content]), G1, max_messages=20, max_chars=4000, timeout_s=5
        )
        assert res["ok"] is False and res["reason"] == reason
        with db.read() as conn:
            assert conn.execute("SELECT COUNT(*) FROM consolidation_watermarks WHERE scope_id = ?", (G1,)).fetchone()[0] == 0

    good = ScriptedProvider([_payload(summary="重试成功", sources=["E1"])])
    res = run_memory_consolidation(db, good, G1, max_messages=20, max_chars=4000, timeout_s=5)
    assert res["ok"] is True
    db.close()


def test_hot_context_is_bounded_scope_isolated_and_rendered_as_untrusted(tmp_path: Path) -> None:
    db = Database(tmp_path / "agent.db")
    with db.transaction() as conn:
        conn.execute(
            "INSERT INTO member_profiles (scope_id, subject_id, display_name, profile_text, familiarity, source_event_ids_json, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (G1, "u1", "合成测试用户 A", "喜欢周末爬山，说话简短", 2, '["evt-ok"]', 1000.0),
        )
        conn.execute(
            "INSERT INTO member_profiles (scope_id, subject_id, display_name, profile_text, familiarity, source_event_ids_json, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (G2, "u1", "合成测试用户 A", "另一个群的清茶画像", 2, '["evt-ok2"]', 1000.0),
        )
        conn.execute(
            "INSERT INTO episode_summaries (scope_id, period_start, period_end, summary, source_event_ids_json, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (G1, 900.0, 1000.0, "周末一起爬山", '["evt-ok"]', 1000.0, 1000.0),
        )
        conn.execute(
            "INSERT INTO expression_styles (scope_id, situation, style, source_event_ids_json, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
            (G1, "打游戏", "用短句吐槽再接梗", '["evt-ok"]', 1000.0, 1000.0),
        )
        conn.execute(
            "INSERT INTO expression_styles (scope_id, situation, style, source_event_ids_json, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
            (G1, "约吃饭", "直接报时间地点", '["evt-ok"]', 900.0, 900.0),
        )

    section = build_hot_memory_section(db, G1, "u1", "今晚打游戏吗")
    assert isinstance(section, ContextSection)
    assert section.trust == "untrusted_user" and section.section_id == "hot_memory"
    assert len(section.content) <= 260
    assert "爬山" in section.content and "打游戏" in section.content
    assert "清茶画像" not in section.content

    empty = build_hot_memory_section(db, G2, "u_other", "无关内容")
    assert empty is None or "爬山" not in empty.content

    built = ContextBuilder(REPO_ROOT / "personas", skills_dir=REPO_ROOT / "skills").build_context(
        scope=Scope("group", G1, "g1@chatroom", display_name="合成测试群"),
        actor=Actor("user", "u1", "合成测试用户 A"),
        event=InboundEvent("evt-h", "g1@chatroom", True, "u1", "合成测试用户 A", "今晚打游戏吗", True),
        persona_name="klee",
        memory=ScopedMemory(db, Scope("group", G1, "g1@chatroom")),
        history=ScopedHistory(db, Scope("group", G1, "g1@chatroom")),
        extra_sections=(section,),
    )
    assert len(built.system_instructions) <= 1500
    assert "打游戏" not in built.system_instructions
    assert any(
        m["role"] == "user" and "打游戏" in str(m["content"]) and "<untrusted_reference_context" in str(m["content"])
        for m in built.messages
    )

    ctx_src = (REPO_ROOT / "wechat_agent" / "memory" / "context.py").read_text(encoding="utf-8")
    for table in ("episode_summaries", "member_profiles", "expression_styles", "derived_sources", "consolidation_watermarks"):
        assert table not in ctx_src
    db.close()


def test_hot_context_excludes_tombstoned_assets(tmp_path: Path) -> None:
    db = Database(tmp_path / "agent.db")
    with db.transaction() as conn:
        conn.execute(
            "INSERT INTO member_profiles (scope_id, subject_id, display_name, profile_text, familiarity, source_event_ids_json, updated_at) VALUES (?, 'u1', '合成测试用户 A', '危险画像', 1, '[\"evt-danger\"]', 1000)",
            (G1,),
        )
        conn.execute(
            "INSERT INTO episode_summaries (scope_id, period_start, period_end, summary, source_event_ids_json, created_at, updated_at) VALUES (?, 1, 2, '危险事件', '[\"evt-danger\"]', 2, 2)",
            (G1,),
        )
        conn.execute(
            "INSERT INTO episode_summaries (scope_id, period_start, period_end, summary, source_event_ids_json, created_at, updated_at) VALUES (?, 3, 4, '安全事件', '[\"evt-safe\"]', 4, 4)",
            (G1,),
        )
        conn.execute(
            "INSERT INTO expression_styles (scope_id, situation, style, source_event_ids_json, created_at, updated_at) VALUES (?, '安全情境', '安全风格', '[\"evt-safe\"]', 4, 4)",
            (G1,),
        )
        conn.execute(
            "INSERT INTO forgotten_sources (scope_id, source_event_id, forgotten_at) VALUES (?, 'evt-danger', 5)",
            (G1,),
        )
        # A scope where every asset is tombstoned must yield no section at all.
        conn.execute(
            "INSERT INTO member_profiles (scope_id, subject_id, display_name, profile_text, familiarity, source_event_ids_json, updated_at) VALUES (?, 'u9', '合成测试用户 B', '危险画像', 1, '[\"evt-bad\"]', 1)",
            (G2,),
        )
        conn.execute(
            "INSERT INTO forgotten_sources (scope_id, source_event_id, forgotten_at) VALUES (?, 'evt-bad', 2)",
            (G2,),
        )

    section = build_hot_memory_section(db, G1, "u1", "安全情境")
    assert section is not None
    assert "危险" not in section.content and "安全" in section.content
    assert build_hot_memory_section(db, G2, "u9", "你好") is None
    db.close()


def test_session_injects_hot_context_as_untrusted_user_message(tmp_path: Path) -> None:
    rt, provider = _make_runtime(tmp_path)
    rt.set_group_enabled("g1@chatroom", True, display_name="合成测试群")
    with rt.db.transaction() as conn:
        conn.execute(
            "INSERT INTO member_profiles (scope_id, subject_id, display_name, profile_text, familiarity, source_event_ids_json, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (G1, "u1", "合成测试用户 A", "说话喜欢用短句", 2, '["evt-hot"]', 1000.0),
        )
    rt.handle_event(
        InboundEvent("hot-1", "g1@chatroom", True, "u1", "合成测试用户 A", "@测试助手 你好", True)
    )
    call = provider.calls[-1]
    joined = json.dumps(call["messages"], ensure_ascii=False)
    assert "说话喜欢用短句" in joined
    assert "说话喜欢用短句" not in call["instructions"]
    assert len(call["instructions"]) <= 1500
    rt.db.close()


def test_scheduler_consolidation_is_nonblocking_and_single_flight(tmp_path: Path) -> None:
    db = Database(tmp_path / "agent.db")
    started = threading.Event()
    release = threading.Event()
    calls = {"n": 0}

    def _slow_callback() -> None:
        calls["n"] += 1
        started.set()
        release.wait(timeout=3.0)

    sched = BackgroundScheduler(
        db=db,
        on_outbound_added=lambda: None,
        on_consolidation_due=_slow_callback,
        consolidation_interval_s=0.001,
        interval_s=3600.0,
    )
    sched._last_consolidation_ts = 0.0
    t0 = time.monotonic()
    sched.tick_once()
    assert time.monotonic() - t0 < 0.5
    assert started.wait(timeout=1.0)

    # A concurrent tick while consolidation is running must not start a second task.
    sched._last_consolidation_ts = 0.0
    t1 = time.monotonic()
    sched.tick_once()
    assert time.monotonic() - t1 < 0.5
    assert calls["n"] == 1

    release.set()
    sched.stop()
    assert sched.stopping is True
    db.close()


def test_scheduler_stop_abandons_inflight_consolidation_without_writes(tmp_path: Path) -> None:
    db = Database(tmp_path / "agent.db")
    _insert_msg(db, scope_id=G1, event_id="evt-1", sender_id="u1", sender_name="合成测试用户 A", content="你好")
    started = threading.Event()
    release = threading.Event()
    provider = BlockingProvider(_payload(summary="不应写入", sources=["E1"]), started, release)
    results: list[dict[str, Any]] = []
    sched_ref: list[BackgroundScheduler] = []

    def _callback() -> None:
        sched = sched_ref[0]
        results.append(
            run_memory_consolidation(
                db,
                provider,
                G1,
                max_messages=20,
                max_chars=4000,
                timeout_s=5,
                should_stop=lambda: sched.stopping,
            )
        )

    sched = BackgroundScheduler(
        db=db,
        on_outbound_added=lambda: None,
        on_consolidation_due=_callback,
        consolidation_interval_s=0.001,
        consolidation_join_timeout_s=0.2,
        interval_s=3600.0,
    )
    sched_ref.append(sched)
    sched._last_consolidation_ts = 0.0
    sched.tick_once()
    assert started.wait(timeout=2.0)

    t0 = time.monotonic()
    sched.stop()
    assert time.monotonic() - t0 < 1.0
    release.set()
    thread = sched._consolidation_thread
    if thread is not None:
        thread.join(timeout=5.0)

    assert results and results[0]["ok"] is False and results[0]["reason"] == "stopped"
    with db.read() as conn:
        assert conn.execute("SELECT COUNT(*) FROM episode_summaries WHERE scope_id = ?", (G1,)).fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM consolidation_watermarks WHERE scope_id = ?", (G1,)).fetchone()[0] == 0
    db.close()


def test_session_consolidation_callback_limits_groups_and_is_single_flight(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rt, _ = _make_runtime(tmp_path, consolidation_max_groups=1)
    rt.set_group_enabled("g1@chatroom", True, display_name="合成测试群 1")
    rt.set_group_enabled("g2@chatroom", True, display_name="合成测试群 2")
    started = threading.Event()
    release = threading.Event()
    calls: list[str] = []

    def _fake_run(db: Database, provider: Any, scope_id: str, **kwargs: Any) -> dict[str, Any]:
        calls.append(scope_id)
        started.set()
        release.wait(timeout=3.0)
        return {"ok": True, "processed": 0, "llm_calls": 0}

    monkeypatch.setattr("wechat_agent.core.session.run_memory_consolidation", _fake_run)
    rt.scheduler._last_consolidation_ts = 0.0
    rt.scheduler.tick_once()
    assert started.wait(timeout=1.0)
    rt.scheduler._last_consolidation_ts = 0.0
    rt.scheduler.tick_once()
    assert len(calls) == 1
    release.set()
    rt.scheduler.stop()
    rt.db.close()
