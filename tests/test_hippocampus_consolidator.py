"""Offline P2.1 hippocampus consolidation, forget tombstones, hot context, and scheduler tests."""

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
from wechat_agent.memory.context import ContextBuilder, ContextSection
from wechat_agent.memory.hot_context import build_hot_memory_section
from wechat_agent.memory.service import ScopedHistory, ScopedMemory
from wechat_agent.storage.db import Database
from wechat_agent.tools.all import register_all_tools
from wechat_agent.types import Actor, InboundEvent, LLMResponse, Scope

REPO_ROOT = Path(__file__).resolve().parent.parent
G1 = "group:g1@chatroom"
G2 = "group:g2@chatroom"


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


def test_schema_consolidation_and_watermark_are_idempotent(tmp_path: Path) -> None:
    from wechat_agent.memory.consolidator import run_memory_consolidation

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
                        "source_event_ids": ["evt-1"],
                    }
                ],
                styles=[
                    {"situation": "约活动", "style": "短句直接约时间", "source_event_ids": ["evt-1", "evt-2"]}
                ],
                sources=["evt-1", "evt-2"],
            )
        ]
    )
    res = run_memory_consolidation(
        db, provider, G1, max_messages=20, max_chars=4000, timeout_s=5.0
    )
    assert res["ok"] is True
    assert res["processed"] == 2 and res["llm_calls"] == 1
    assert res["watermark"] == 2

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
    from wechat_agent.memory.consolidator import run_memory_consolidation

    db = Database(tmp_path / "agent.db")
    # Same sender id and same message shape in two different groups.
    _insert_msg(db, scope_id=G1, event_id="a1", sender_id="u_shared", sender_name="合成测试用户 A", content="A 群聊咖啡")
    _insert_msg(db, scope_id=G2, event_id="b1", sender_id="u_shared", sender_name="合成测试用户 A", content="B 群聊清茶")
    provider = ScriptedProvider(
        [
            _payload(
                summary="A 群聊咖啡",
                profiles=[{"subject": "UserA", "profile_text": "A 群喜欢咖啡", "source_event_ids": ["a1"]}],
                sources=["a1"],
            ),
            _payload(
                summary="B 群聊清茶",
                profiles=[{"subject": "UserA", "profile_text": "B 群喜欢清茶", "source_event_ids": ["b1"]}],
                sources=["b1"],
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

    # Prompt text never contains raw group ids or account ids.
    prompt = json.dumps(provider.calls[0]["messages"], ensure_ascii=False)
    assert "g1@chatroom" not in prompt and "u_shared" not in prompt
    assert "UserA" in prompt
    db.close()


def test_forget_purges_derived_assets_and_blocks_resurrection(tmp_path: Path) -> None:
    from wechat_agent.memory.consolidator import run_memory_consolidation

    db = Database(tmp_path / "agent.db")
    scope = Scope("group", G1, "g1@chatroom")
    _insert_msg(db, scope_id=G1, event_id="evt-r1", sender_id="u1", sender_name="合成测试用户 A", content="秘密暗号是蓝莓派")
    provider = ScriptedProvider(
        [
            _payload(
                summary="关于蓝莓派的私密事件",
                profiles=[{"subject": "UserA", "profile_text": "暗号是蓝莓派", "source_event_ids": ["evt-r1"]}],
                styles=[{"situation": "对暗号", "style": "只说蓝莓派", "source_event_ids": ["evt-r1"]}],
                sources=["evt-r1"],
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
                        "source_event_ids": ["evt-r1", "evt-r2"],
                    }
                ],
                sources=["evt-r1", "evt-r2"],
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


def test_invalid_json_and_provider_failure_fail_closed_without_watermark(tmp_path: Path) -> None:
    from wechat_agent.memory.consolidator import run_memory_consolidation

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

    good = ScriptedProvider([_payload(summary="重试成功", sources=["evt-1"])])
    res3 = run_memory_consolidation(db, good, G1, max_messages=20, max_chars=4000, timeout_s=5)
    assert res3["ok"] is True
    with db.read() as conn:
        assert conn.execute("SELECT COUNT(*) FROM episode_summaries WHERE scope_id = ?", (G1,)).fetchone()[0] == 1
        assert conn.execute("SELECT last_message_id FROM consolidation_watermarks WHERE scope_id = ?", (G1,)).fetchone()[0] == 1
    db.close()


def test_hot_context_is_bounded_scope_isolated_and_rendered_as_untrusted(tmp_path: Path) -> None:
    db = Database(tmp_path / "agent.db")
    with db.transaction() as conn:
        conn.execute(
            "INSERT INTO member_profiles (scope_id, subject_id, display_name, profile_text, familiarity, source_event_ids_json, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (G1, "u1", "合成测试用户 A", "喜欢周末爬山，说话简短", 2, "[]", 1000.0),
        )
        conn.execute(
            "INSERT INTO member_profiles (scope_id, subject_id, display_name, profile_text, familiarity, source_event_ids_json, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (G2, "u1", "合成测试用户 A", "另一个群的清茶画像", 2, "[]", 1000.0),
        )
        conn.execute(
            "INSERT INTO episode_summaries (scope_id, period_start, period_end, summary, source_event_ids_json, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (G1, 900.0, 1000.0, "周末一起爬山", "[]", 1000.0, 1000.0),
        )
        conn.execute(
            "INSERT INTO expression_styles (scope_id, situation, style, source_event_ids_json, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
            (G1, "打游戏", "用短句吐槽再接梗", "[]", 1000.0, 1000.0),
        )
        conn.execute(
            "INSERT INTO expression_styles (scope_id, situation, style, source_event_ids_json, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
            (G1, "约吃饭", "直接报时间地点", "[]", 900.0, 900.0),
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


def test_session_injects_hot_context_as_untrusted_user_message(tmp_path: Path) -> None:
    rt, provider = _make_runtime(tmp_path)
    rt.set_group_enabled("g1@chatroom", True, display_name="合成测试群")
    with rt.db.transaction() as conn:
        conn.execute(
            "INSERT INTO member_profiles (scope_id, subject_id, display_name, profile_text, familiarity, source_event_ids_json, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (G1, "u1", "合成测试用户 A", "说话喜欢用短句", 2, "[]", 1000.0),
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
