"""Issue #13: group display-name suffix must not leak into the body of a pure @.

Covers:
1. The full per-group display name (with a bracketed status suffix), the canonical
   nickname, a persona alias, and an optional space after `@` are all recognised as
   self mentions and stripped to an empty body -> `empty_mention` planner trigger.
2. Three sequential pure @s (same or different senders) produce at most one reply;
   later ones are deterministically skipped by the short per-scope cooldown.
3. Only the runtime's own display name is stripped: real body text, ordinary
   brackets, and another member whose nickname starts with the bot's name survive.
4. The display name is read from heartbeat-populated per-group members (no hardcode).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Sequence

from wechat_agent.config import AgentConfig
from wechat_agent.core.session import SessionRuntime
from wechat_agent.core.tools import ToolRegistry
from wechat_agent.storage.db import Database
from wechat_agent.tools.builtin import register_builtin_tools
from wechat_agent.types import InboundEvent, LLMResponse

GROUP_ID = "g_suffix@chatroom"
BOT_NICK = "合成助手"
BOT_UID = "wxid_synthetic_bot"
DISPLAY_NAME = "合成助手（状态）"


class MainProvider:
    """Right-Brain provider: records calls and answers once."""

    def __init__(self, reply: str = "我在，需要我做什么？") -> None:
        self.reply = reply
        self.calls: list[dict[str, Any]] = []

    def chat(self, **kwargs: Any) -> LLMResponse:
        self.calls.append(kwargs)
        return LLMResponse(content=self.reply)


class PlannerProvider:
    """Left-Brain provider returning a fixed JSON decision and recording payloads."""

    def __init__(self, action: str = "reply") -> None:
        self.action = action
        self.calls: list[dict[str, Any]] = []

    def chat(self, **kwargs: Any) -> LLMResponse:
        self.calls.append(kwargs)
        return LLMResponse(
            content=json.dumps(
                {"action": self.action, "reason": f"test_{self.action}"}, ensure_ascii=False
            )
        )


def _make_runtime(tmp_path: Path) -> tuple[SessionRuntime, MainProvider, PlannerProvider]:
    personas_dir = tmp_path / "personas"
    personas_dir.mkdir()
    (personas_dir / "assistant.md").write_text(
        "---\nname: 助手\naliases: [小助手]\n---\n你是助手。", encoding="utf-8"
    )
    cfg = AgentConfig(
        data_dir=tmp_path / "data",
        personas_dir=personas_dir,
        admin_user_id="wxid_admin",
        group_cooldown_s=0.0,
        group_hourly_cap=0,
        burst_quiet_s=0.0,
        burst_max_wait_s=1.0,
        empty_mention_quiet_s=0.05,
        output_dedup_window_s=0.0,
        group_prompt_dedup_window_s=0.0,
        in_dialog_window_s=0.0,
    )
    db = Database(cfg.db_path)
    registry = ToolRegistry()
    register_builtin_tools(registry, personas_dir=personas_dir, default_persona="assistant")
    main = MainProvider()
    planner = PlannerProvider()
    rt = SessionRuntime(config=cfg, db=db, provider=main, registry=registry, planner_provider=planner)
    rt.sync_heartbeat(startup=True, self_nick=BOT_NICK)
    rt.set_group_enabled(GROUP_ID, True, display_name="合成测试群")
    _sync_heartbeat_members(rt)
    return rt, main, planner


def _sync_heartbeat_members(
    rt: SessionRuntime,
    *,
    bot_name: str = DISPLAY_NAME,
    extra_members: Sequence[dict[str, Any]] = (),
) -> None:
    members = [{"id": BOT_UID, "name": bot_name, "aliases": []}, *extra_members]
    rt.sync_heartbeat(
        startup=False,
        self_nick=BOT_NICK,
        groups=[
            {
                "id": GROUP_ID,
                "name": "合成测试群",
                "memberCount": len(members),
                "members": list(members),
            }
        ],
    )


def _event(
    event_id: str,
    text: str,
    *,
    mentioned: bool,
    sender: str = "u1",
    sender_name: str = "合成测试用户甲",
) -> InboundEvent:
    return InboundEvent(
        event_id=event_id,
        conversation_id=GROUP_ID,
        is_group=True,
        sender_id=sender,
        sender_name=sender_name,
        text=text,
        mentioned=mentioned,
        timestamp=time.time(),
        account_id=BOT_UID,
    )


def _planner_payload(provider: PlannerProvider, index: int = 0) -> str:
    return str(provider.calls[index]["messages"][-1]["content"])


def _main_payload(provider: MainProvider, index: int = 0) -> str:
    return json.dumps(provider.calls[index]["messages"], ensure_ascii=False)


def _last_user_content(provider: Any, index: int = 0) -> str:
    return str(provider.calls[index]["messages"][-1]["content"])


def _outbound_count(db: Database) -> int:
    with db.read() as conn:
        return int(conn.execute("SELECT COUNT(*) FROM outbound_commands").fetchone()[0])


def test_full_group_display_name_becomes_pure_empty_mention(tmp_path: Path) -> None:
    rt, main, planner = _make_runtime(tmp_path)
    try:
        outcome = rt.handle_event(_event("full-1", f"@{DISPLAY_NAME}", mentioned=True))
        assert outcome.reason == "agent_replied"
        assert len(outcome.outbound_ids) == 1
        assert len(planner.calls) == 1
        payload = _planner_payload(planner)
        assert "触发信号：empty_mention" in payload
        assert "单独@了你" in payload
        assert len(main.calls) == 1
        assert "（状态）" not in _last_user_content(main)
        assert "单独@了你" in _last_user_content(main)
        assert _outbound_count(rt.db) == 1
    finally:
        rt.db.close()


def test_canonical_alias_and_spaced_display_name_are_pure_empty(tmp_path: Path) -> None:
    cases = [
        ("canonical", f"@{BOT_NICK}", True),
        ("spaced", f"@ {DISPLAY_NAME}", True),
        ("alias", "@小助手（状态）", False),
        ("alias-bare", "@小助手", False),
    ]
    for name, text, mentioned in cases:
        case_dir = tmp_path / name
        case_dir.mkdir()
        rt, main, planner = _make_runtime(case_dir)
        try:
            outcome = rt.handle_event(
                _event(f"{name}-1", text, mentioned=mentioned)
            )
            assert outcome.reason == "agent_replied", name
            assert len(planner.calls) == 1, name
            assert "触发信号：empty_mention" in _planner_payload(planner), name
            assert len(main.calls) == 1, name
            assert _outbound_count(rt.db) == 1, name
        finally:
            rt.db.close()


def test_three_sequential_pure_mentions_reply_at_most_once(tmp_path: Path) -> None:
    rt, main, planner = _make_runtime(tmp_path)
    try:
        first = rt.handle_event(_event("seq-1", f"@{DISPLAY_NAME}", mentioned=True))
        assert first.reason == "agent_replied"
        assert len(first.outbound_ids) == 1

        # Same sender, then a different sender: both land after the bot already replied.
        second = rt.handle_event(_event("seq-2", f"@{DISPLAY_NAME}", mentioned=True))
        third = rt.handle_event(
            _event(
                "seq-3",
                f"@{DISPLAY_NAME}",
                mentioned=True,
                sender="u2",
                sender_name="合成测试用户乙",
            )
        )
        assert second.reason == "empty_mention_cooldown"
        assert third.reason == "empty_mention_cooldown"
        assert not second.outbound_ids and not third.outbound_ids

        assert len(planner.calls) == 1
        assert len(main.calls) == 1
        assert _outbound_count(rt.db) == 1
        with rt.db.read() as conn:
            rows = conn.execute(
                "SELECT error FROM inbox_tasks WHERE event_id IN (?, ?) ORDER BY event_id",
                ("seq-2", "seq-3"),
            ).fetchall()
        assert [str(r["error"]) for r in rows] == [
            "empty_mention_cooldown",
            "empty_mention_cooldown",
        ]
    finally:
        rt.db.close()


def test_mention_suffix_does_not_swallow_body_or_brackets(tmp_path: Path) -> None:
    rt, main, planner = _make_runtime(tmp_path)
    try:
        body = "请看[重要]内容"
        outcome = rt.handle_event(
            _event("body-1", f"@{DISPLAY_NAME} {body}", mentioned=True)
        )
        assert outcome.reason == "agent_replied"
        assert len(planner.calls) == 0  # non-empty body keeps the direct @ path
        assert len(main.calls) == 1
        content = _last_user_content(main)
        assert body in content
        assert "（状态）" not in content
        assert _outbound_count(rt.db) == 1
    finally:
        rt.db.close()

    second_dir = tmp_path / "bracket"
    second_dir.mkdir()
    rt2, main2, _ = _make_runtime(second_dir)
    try:
        text = "看[状态]这个 @合成助手"
        outcome = rt2.handle_event(_event("body-2", text, mentioned=True))
        assert outcome.reason == "agent_replied"
        payload = _main_payload(main2)
        assert "看[状态]这个" in payload

        # A square-bracket suffix is ordinary body content, not a status suffix.
        bracket = rt2.handle_event(
            _event("body-3", "@合成助手[重要] 请看", mentioned=True)
        )
        assert bracket.reason == "agent_replied"
        assert "@合成助手[重要]" in _last_user_content(main2, 1)
    finally:
        rt2.db.close()


def test_other_member_nickname_with_self_prefix_is_not_swallowed(tmp_path: Path) -> None:
    rt, main, planner = _make_runtime(tmp_path)
    try:
        _sync_heartbeat_members(
            rt, extra_members=[{"id": "wxid_fan", "name": "合成助手粉丝", "aliases": []}]
        )
        text = "@合成助手粉丝 你好"
        # Simulate the adapter's naive substring flag: it only proves a self mention
        # exists somewhere, never that this particular token belongs to the bot.
        outcome = rt.handle_event(_event("fan-1", text, mentioned=True))
        assert outcome.reason == "agent_replied"
        assert len(planner.calls) == 0
        assert len(main.calls) == 1
        payload = _main_payload(main)
        assert "@合成助手粉丝 你好" in payload
    finally:
        rt.db.close()


def test_heartbeat_display_name_update_changes_stripping(tmp_path: Path) -> None:
    rt, _, _ = _make_runtime(tmp_path)
    try:
        scope_id = f"group:{GROUP_ID}"
        first_names = rt._self_mention_names(scope_id, BOT_UID, "assistant")
        assert "合成助手·在线" not in first_names

        _sync_heartbeat_members(rt, bot_name="合成助手·在线")
        names = rt._self_mention_names(scope_id, BOT_UID, "assistant")
        assert "合成助手·在线" in names
        assert rt._strip_mention(f"@合成助手·在线 {DISPLAY_NAME}", names) == "合成助手（状态）"

        _sync_heartbeat_members(rt, bot_name="合成助手·忙碌")
        names2 = rt._self_mention_names(scope_id, BOT_UID, "assistant")
        assert "合成助手·忙碌" in names2
        assert rt._strip_mention("@合成助手·忙碌", names2) == ""
    finally:
        rt.db.close()
