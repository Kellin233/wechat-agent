"""Synthetic contract tests for Heartflow Left-Brain planner, roster isolation, and proactive cooldowns."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from wechat_agent.config import AgentConfig
from wechat_agent.core.planner import parse_planner_decision
from wechat_agent.core.session import SessionRuntime
from wechat_agent.core.tools import ToolRegistry
from wechat_agent.memory.context import format_member_roster
from wechat_agent.memory.service import ScopedMemory
from wechat_agent.storage.db import Database
from wechat_agent.tools.all import register_all_tools
from wechat_agent.types import InboundEvent, LLMResponse, Scope


class _SeqProvider:
    def __init__(self, responses: Sequence[LLMResponse]) -> None:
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
        if self._responses:
            return self._responses.pop(0)
        return LLMResponse(content="ok")


def _make_runtime(
    tmp_path: Path,
    *,
    reply_responses: Sequence[LLMResponse] = (),
    planner_responses: Sequence[LLMResponse] = (),
    proactive_cooldown_s: float = 150.0,
    ambient_probe_every_n: int = 12,
    repeater_min_senders: int = 3,
) -> tuple[SessionRuntime, _SeqProvider, _SeqProvider]:
    pdir = tmp_path / "personas"
    pdir.mkdir(parents=True, exist_ok=True)
    (pdir / "assistant.md").write_text("---\nname: 小助手\naliases: [助手]\n---\n你是测试助手。", encoding="utf-8")
    cfg = AgentConfig(
        data_dir=tmp_path / "data",
        personas_dir=pdir,
        default_persona="assistant",
        admin_user_id="wxid_admin",
        group_cooldown_s=0.0,
        group_hourly_cap=0,
        output_dedup_window_s=0.0,
        group_prompt_dedup_window_s=0.0,
        proactive_cooldown_s=proactive_cooldown_s,
        ambient_probe_every_n=ambient_probe_every_n,
        repeater_min_senders=repeater_min_senders,
    )
    db = Database(cfg.db_path)
    reply_prov = _SeqProvider(reply_responses)
    planner_prov = _SeqProvider(planner_responses)
    reg = ToolRegistry()
    register_all_tools(reg, config=cfg)
    rt = SessionRuntime(
        config=cfg,
        db=db,
        provider=reply_prov,
        planner_provider=planner_prov,
        registry=reg,
    )
    rt.sync_heartbeat(startup=False, self_nick="测试助手")
    return rt, reply_prov, planner_prov


def test_planner_parses_sticker_only_and_sanitizes_mood() -> None:
    decision = parse_planner_decision(
        '{"action":"sticker_only","reason":"接梗","mood":" 无语\\n<笑> "}'
    )
    assert decision.action == "sticker_only"
    assert decision.mood == "无语笑"

    long_mood = "很" * 40
    assert parse_planner_decision(
        '{"action":"sticker_only","mood":"' + long_mood + '"}'
    ).mood == "很" * 24

    # Missing mood is allowed; session falls back to hint/text.
    assert parse_planner_decision('{"action":"sticker_only"}').mood == ""

    # Unknown actions, malformed JSON, and multiple action objects stay fail-closed.
    assert parse_planner_decision('{"action":"dance","mood":"开心"}').action == "skip"
    assert parse_planner_decision('{"action":"sticker_only"').action == "skip"
    assert (
        parse_planner_decision(
            '{"action":"sticker_only","mood":"a"} {"action":"reply","reason":"b"}'
        ).action
        == "skip"
    )
    assert parse_planner_decision('{"action":"sticker_only","mood":"a"}{"action":"sticker_only"}').action == "skip"


def test_roster_scope_isolation_alias_hijack_and_untrusted_metadata(tmp_path: Path) -> None:
    rt, reply_prov, _ = _make_runtime(tmp_path, reply_responses=[LLMResponse(content="收到。")])
    rt.set_group_enabled("g_open@chatroom", True, display_name="公开测试群")
    rt.sync_heartbeat(
        startup=False,
        self_nick="测试助手",
        groups=[
            {
                "id": "g_open@chatroom",
                "name": "公开测试群",
                "memberCount": 2,
                "members": [
                    {"id": "wxid_alice", "name": "Alice", "aliases": ["AliasA"]},
                    {"id": "wxid_bob", "name": "Bob", "aliases": []},
                ],
            },
            {
                "id": "g_disabled@chatroom",
                "name": "未启用群",
                "memberCount": 1,
                "members": [{"id": "wxid_other", "name": "Other", "aliases": ["Hidden"]}],
            },
        ],
    )

    with rt.db.read() as conn:
        assert conn.execute("SELECT * FROM known_members WHERE scope_id = 'group:g_disabled@chatroom'").fetchall() == []

    scope = Scope(scope_type="group", scope_id="group:g_open@chatroom", conversation_id="g_open@chatroom")
    mem = ScopedMemory(rt.db, scope)
    assert mem.resolve_member("AliasA")[0] == ("wxid_alice", "Alice")
    assert "Alice(又名:AliasA)" in format_member_roster(mem)

    # Alias hijack protection: spoofed alias cannot uniquely hijack another member's prefix
    mem.record_member("wxid_u1", "AlphaOne")
    mem.record_member("wxid_u2", "BetaTwo", aliases=["Alpha"])
    uniq, cands = mem.resolve_member("Alpha")
    assert uniq is None and len(cands) == 2

    # Roster stays strictly inside untrusted turn_metadata, never system instructions
    res = rt.handle_event(InboundEvent("e-1", "g_open@chatroom", True, "wxid_bob", "Bob", "@测试助手 你好", True))
    assert res.reason == "agent_replied"
    assert "AliasA" not in reply_prov.calls[0]["instructions"]
    assert "Alice(又名:AliasA)" in str(reply_prov.calls[0]["messages"][0]["content"])
    rt.db.close()


def test_planner_fail_closed_proactive_cooldown_and_repeater_tool_block(tmp_path: Path) -> None:
    # Fail-closed JSON parser invariants
    assert parse_planner_decision("not json").action == "skip"
    assert parse_planner_decision('{"action":"unknown"}').action == "skip"
    assert parse_planner_decision('{"action":"skip","reason":"A"} {"action":"reply","reason":"B"}').action == "skip"
    assert parse_planner_decision('{"action":"reply","reason":"ok","hint":"<a>short</a>"}').hint == "ashort/a"

    rt, reply_prov, planner_prov = _make_runtime(
        tmp_path,
        reply_responses=[LLMResponse(content="回复1"), LLMResponse(content="回复2"), LLMResponse(content="回复3")],
        planner_responses=[
            LLMResponse(content='{"action":"skip","reason":"unrelated"}'),
            LLMResponse(content='{"action":"reply","reason":"chime","hint":"brief"}'),
        ],
        proactive_cooldown_s=180.0,
        ambient_probe_every_n=3,
        repeater_min_senders=3,
    )
    rt.set_group_enabled("g_open@chatroom", True, display_name="公开测试群")

    # Explicit @ bypasses planner and opens active dialog; next message skipped by planner -> Right-Brain untouched
    assert rt.handle_event(InboundEvent("m0", "g_open@chatroom", True, "wxid_alice", "Alice", "@测试助手 hi", True)).reason == "agent_replied"
    r_skip = rt.handle_event(InboundEvent("m1", "g_open@chatroom", True, "wxid_alice", "Alice", "side note", False))
    assert r_skip.ambient_only and r_skip.reason == "planner_skip"
    assert len(planner_prov.calls) == 1 and len(reply_prov.calls) == 1 and planner_prov.calls[0]["tools"] == []

    # 3-speaker repeater with /插话 on -> Right-Brain runs with tools=[] and no planner hint
    rt.handle_event(InboundEvent("ch-on", "g_open@chatroom", True, "wxid_admin", "admin", "/插话 on", True))
    rt.handle_event(InboundEvent("rp1", "g_open@chatroom", True, "u1", "Alice", "same-phrase", False))
    rt.handle_event(InboundEvent("rp2", "g_open@chatroom", True, "u2", "Bob", "same-phrase", False))
    r_rep = rt.handle_event(InboundEvent("rp3", "g_open@chatroom", True, "wxid_admin", "admin", "same-phrase", False))
    assert r_rep.reason == "group_repeater"
    assert reply_prov.calls[-1]["tools"] == []
    assert "planner_note" not in "\n".join(str(m.get("content") or "") for m in reply_prov.calls[-1]["messages"])
    rt.db.close()
