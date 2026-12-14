"""Unit tests for structured ingress identity, per-group bot nickname sync, and mention stripping."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from wechat_agent.config import AgentConfig
from wechat_agent.core.ingress import (
    BotIdentityRegistry,
    matches_bot_display_name,
    strip_bot_mentions,
)
from wechat_agent.core.session import SessionRuntime
from wechat_agent.core.tools import ToolRegistry
from wechat_agent.storage.db import Database
from wechat_agent.tools.builtin import register_builtin_tools
from wechat_agent.types import InboundEvent, LLMResponse

REPO_ROOT = Path(__file__).resolve().parent.parent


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
        self.calls.append({"instructions": instructions, "messages": list(messages), "tools": list(tools)})
        return self._responses.pop(0) if self._responses else LLMResponse(content="ok")


def test_bot_identity_registry_per_group_nickname_and_strip() -> None:
    reg = BotIdentityRegistry()
    reg.global_nick = "星际派蒙"
    reg.set_group_nick("group:g1@chatroom", "蒙德小太阳")

    names_g1 = reg.names_for_scope("group:g1@chatroom", persona_aliases=("可莉",))
    assert "蒙德小太阳" in names_g1 and "星际派蒙" in names_g1
    # Group 2 must NOT inherit Group 1's custom group nickname
    names_g2 = reg.names_for_scope("group:g2@chatroom", persona_aliases=("可莉",))
    assert "蒙德小太阳" not in names_g2 and "星际派蒙" in names_g2

    # Completely renamed group nickname strips cleanly while keeping @other mentions
    assert strip_bot_mentions("@蒙德小太阳\u2005 帮我问下 @小张\u2005 吃啥", bot_names=names_g1) == "帮我问下 @小张\u2005 吃啥"
    assert strip_bot_mentions("@蒙德小太阳", bot_names=names_g1, mentioned=True) == ""
    assert matches_bot_display_name("蒙德小太阳", names_g1) is True
    assert matches_bot_display_name("星际派蒙（升级中）", names_g2) is True


def test_standalone_unknown_renamed_empty_mention_falls_back_cleanly() -> None:
    # Even BEFORE the next heartbeat syncs a brand-new group nickname, if WeChat set
    # `mentioned=True` and the entire text is a single `@<new_nick>` with no other user resolved,
    # strip_bot_mentions normalizes it to "" (empty mention) instead of leaking fake text.
    assert (
        strip_bot_mentions(
            "@全新神秘昵称\u2005",
            bot_names=("星际派蒙",),
            mentioned=True,
            mentioned_other_ids=(),
        )
        == ""
    )
    # If another member WAS resolved in `mentioned_other_ids`, do NOT strip that mention
    assert (
        strip_bot_mentions(
            "@小张\u2005",
            bot_names=("星际派蒙",),
            mentioned=True,
            mentioned_other_ids=("u_zhang",),
        )
        == "@小张"
    )


def test_session_heartbeat_syncs_per_group_bot_nick_for_mentions_and_quotes(tmp_path: Path) -> None:
    cfg = AgentConfig(
        data_dir=tmp_path / "data",
        personas_dir=REPO_ROOT / "personas",
        skills_dir=REPO_ROOT / "skills",
        default_persona="klee",
        empty_mention_quiet_s=0.05,
        heartflow_mode="soft",
    )
    db = Database(cfg.db_path)
    reg = ToolRegistry()
    register_builtin_tools(reg, personas_dir=cfg.personas_dir, default_persona="klee")
    reply_prov = _SeqProvider([LLMResponse(content="收到啦！")])
    planner_prov = _SeqProvider([LLMResponse(content='{"action":"skip","reason":"already_replied"}')])
    rt = SessionRuntime(config=cfg, db=db, provider=reply_prov, planner_provider=planner_prov, registry=reg)
    rt.set_group_enabled("g_rename@chatroom", True, display_name="改名测试群")
    rt.sync_heartbeat(
        startup=False,
        self_nick="星际派蒙",
        groups=[
            {
                "id": "g_rename@chatroom",
                "name": "改名测试群",
                "memberCount": 5,
                "selfGroupNick": "蒙德小太阳",
            }
        ],
    )

    # 1. Pure empty @ using the totally renamed group nickname -> empty_mention to planner
    r_empty = rt.handle_event(
        InboundEvent(
            event_id="ev-ren-1",
            conversation_id="g_rename@chatroom",
            is_group=True,
            sender_id="u1",
            sender_name="Alice",
            text="@蒙德小太阳",
            mentioned=True,
        )
    )
    assert r_empty.ambient_only is True
    assert len(planner_prov.calls) == 1
    assert "触发信号：empty_mention" in planner_prov.calls[0]["messages"][-1]["content"]

    # 2. Quoting the renamed group nickname bypasses planner directly to Right-Brain
    r_quote = rt.handle_event(
        InboundEvent(
            event_id="ev-ren-2",
            conversation_id="g_rename@chatroom",
            is_group=True,
            sender_id="u1",
            sender_name="Alice",
            text="真的吗 [引用 蒙德小太阳：昨天去炸鱼了]",
            mentioned=False,
        )
    )
    assert r_quote.reason == "agent_replied"
    assert len(reply_prov.calls) == 1
    assert len(planner_prov.calls) == 1  # Planner NOT called for direct bot quote
    db.close()
