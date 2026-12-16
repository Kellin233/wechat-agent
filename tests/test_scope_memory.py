"""Tests for strict DM / Group A / Group B isolation and atomic /forget semantics."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from wechat_agent.config import AgentConfig
from wechat_agent.core.session import SessionRuntime
from wechat_agent.core.tools import ToolRegistry
from wechat_agent.memory.service import ScopedMemory
from wechat_agent.storage.db import Database
from wechat_agent.tools.builtin import register_builtin_tools
from wechat_agent.types import InboundEvent, LLMResponse, Scope


class RecordingProvider:
    def __init__(self, reply: str = "收到") -> None:
        self.reply = reply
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
        return LLMResponse(content=self.reply)


def _make_runtime(tmp_path: Path) -> tuple[SessionRuntime, RecordingProvider]:
    personas_dir = tmp_path / "personas"
    personas_dir.mkdir()
    (personas_dir / "assistant.txt").write_text("你是测试助手。", encoding="utf-8")

    cfg = AgentConfig(
        data_dir=tmp_path / "data",
        personas_dir=personas_dir,
        admin_user_id="wxid_admin",
        group_cooldown_s=0.0,
    )
    db = Database(cfg.db_path)
    provider = RecordingProvider()
    reg = ToolRegistry()
    register_builtin_tools(reg, personas_dir=personas_dir, default_persona="assistant")
    rt = SessionRuntime(config=cfg, db=db, provider=provider, registry=reg)
    return rt, provider


def test_local_persona_text_is_selected_per_scene_and_refreshed(tmp_path: Path) -> None:
    from wechat_agent.core.voice_profile import load_profile
    from wechat_agent.memory.context import CORE_POLICY, load_persona_meta

    rt, provider = _make_runtime(tmp_path)
    root = rt.config.data_dir / "persona_prompts"
    root.mkdir()
    voice = load_profile(rt.config, "assistant")
    meta = load_persona_meta(rt.config.personas_dir, "assistant")
    group = "synthetic@chatroom"
    rt.set_group_enabled(group, True)

    def ask(key, is_group):
        calls = len(provider.calls)
        rt.handle_event(InboundEvent(key, group if is_group else "wxid_admin", is_group,
                                     "wxid_admin", "Alice", "问候 " + key, mentioned=True))
        assert len(provider.calls) > calls
        instructions = provider.calls[-1]["instructions"]
        assert instructions.count(CORE_POLICY) == 1
        return instructions

    try:
        direct = root / "assistant.dm.txt"
        public = root / "assistant.group.txt"
        long_text = "合成私聊设定" + "甲乙丙丁" * 800 + "结尾"
        direct.write_text(long_text, encoding="utf-8-sig")
        (root / "other.group.txt").write_text("其他人设", encoding="utf8")
        assert ask("dm1", False).startswith(long_text)
        default = ask("g1", True)
        assert default.startswith("你是测试助手") and "合成私聊设定" not in default and "其他人设" not in default
        public.write_text("合成群聊设定", encoding="utf8")
        assert ask("g2", True).startswith("合成群聊设定")
        direct.unlink()
        assert ask("dm2", False).startswith("你是测试助手")
        public.write_bytes(b"\xff")
        assert ask("g3", True).startswith("你是测试助手")
        assert load_profile(rt.config, "assistant") == voice
        assert load_persona_meta(rt.config.personas_dir, "assistant") == meta
    finally:
        rt.db.close()


def test_local_persona_text_requires_an_existing_role_and_a_regular_file(tmp_path: Path) -> None:
    from wechat_agent.memory.context import ContextBuilder

    base, root = tmp_path / "personas", tmp_path / "persona_prompts"
    base.mkdir()
    root.mkdir()
    (base / "assistant.txt").write_text("默认", encoding="utf8")
    (base / "测试 角色.md").write_text("原文", encoding="utf8")
    (root / "other.dm.txt").write_text("未注册", encoding="utf8")
    (tmp_path / "outside.txt").write_text("目录外", encoding="utf8")
    builder = ContextBuilder(base, persona_prompts_dir=root)
    assert builder._persona_body("other", "dm") == "默认"
    assert builder._persona_body("../outside", "dm") == "默认"
    local = root / "测试 角色.group.txt"
    local.write_text("  \n", encoding="utf8")
    assert builder._persona_body("测试 角色", "group") == "原文"
    local.write_text("新正文", encoding="utf8")
    assert builder._persona_body("测试 角色", "group") == "新正文"
    local.unlink()
    try:
        local.symlink_to(tmp_path / "outside.txt")
    except OSError as exc:
        if getattr(exc, "winerror", None) == 1314:  # Windows without symlink privileges
            return
        raise
    assert builder._persona_body("测试 角色", "group") == "原文"


def test_dm_group_a_group_b_hard_isolation(tmp_path: Path) -> None:
    rt, provider = _make_runtime(tmp_path)
    rt.set_group_enabled("groupA@chatroom", True, display_name="A群")
    rt.set_group_enabled("groupB@chatroom", True, display_name="B群")

    # 1. DM private secret for wxid_admin
    r1 = rt.handle_event(
        InboundEvent(
            event_id="e-dm-1",
            conversation_id="wxid_admin",
            is_group=False,
            sender_id="wxid_admin",
            sender_name="admin",
            text="/remember 私聊秘密：不吃辣且正在准备面试",
        )
    )
    assert "已记住" in r1.reply_text

    # 2. Group A trait for the SAME wxid_admin + Group A culture
    rt.handle_event(
        InboundEvent(
            event_id="e-ga-seen",
            conversation_id="groupA@chatroom",
            is_group=True,
            sender_id="wxid_admin",
            sender_name="admin",
            text="大家好",
            mentioned=False,
            group_name="A群",
        )
    )
    r2 = rt.handle_event(
        InboundEvent(
            event_id="e-ga-mem",
            conversation_id="groupA@chatroom",
            is_group=True,
            sender_id="wxid_admin",
            sender_name="admin",
            text="/记人 admin 在A群负责周五订羽毛球场",
            mentioned=True,
            group_name="A群",
        )
    )
    assert "已记住" in r2.reply_text

    # 3. Group B culture
    rt.handle_event(
        InboundEvent(
            event_id="e-gb-mem",
            conversation_id="groupB@chatroom",
            is_group=True,
            sender_id="wxid_admin",
            sender_name="admin",
            text="/记群 B群是二次元摸鱼群",
            mentioned=True,
            group_name="B群",
        )
    )

    # 4. Trigger LLM in Group A -> MUST see A群 trait, MUST NOT see DM secret or B群 culture
    rt.handle_event(
        InboundEvent(
            event_id="e-ga-chat",
            conversation_id="groupA@chatroom",
            is_group=True,
            sender_id="wxid_admin",
            sender_name="admin",
            text="周五什么安排？",
            mentioned=True,
            group_name="A群",
        )
    )
    last_msgs = str(provider.calls[-1]["messages"])
    assert "羽毛球场" in last_msgs
    assert "私聊秘密" not in last_msgs
    assert "二次元摸鱼群" not in last_msgs

    # 5. Trigger LLM in Group B -> MUST see B群 culture, MUST NOT see DM secret or A群 trait
    rt.handle_event(
        InboundEvent(
            event_id="e-gb-chat",
            conversation_id="groupB@chatroom",
            is_group=True,
            sender_id="wxid_admin",
            sender_name="admin",
            text="今天聊点啥",
            mentioned=True,
            group_name="B群",
        )
    )
    last_msgs_b = str(provider.calls[-1]["messages"])
    assert "二次元摸鱼群" in last_msgs_b
    assert "私聊秘密" not in last_msgs_b
    assert "羽毛球场" not in last_msgs_b


def test_forget_advances_context_version_while_new_keeps_memory(tmp_path: Path) -> None:
    rt, provider = _make_runtime(tmp_path)

    # Save a memory and chat about it
    mem_res = rt.handle_event(
        InboundEvent(
            event_id="e1",
            conversation_id="wxid_admin",
            is_group=False,
            sender_id="wxid_admin",
            sender_name="admin",
            text="/remember 我的暗号是蓝莓派",
        )
    )
    assert "#1" in mem_res.reply_text

    rt.handle_event(
        InboundEvent(
            event_id="e2",
            conversation_id="wxid_admin",
            is_group=False,
            sender_id="wxid_admin",
            sender_name="admin",
            text="我刚才说的暗号是蓝莓派，记住了吗？",
        )
    )
    assert "蓝莓派" in str(provider.calls[-1]["messages"])

    # /new keeps long-term memory, clears prior turns
    rt.handle_event(
        InboundEvent(
            event_id="e3",
            conversation_id="wxid_admin",
            is_group=False,
            sender_id="wxid_admin",
            sender_name="admin",
            text="/new",
        )
    )
    rt.handle_event(
        InboundEvent(
            event_id="e4",
            conversation_id="wxid_admin",
            is_group=False,
            sender_id="wxid_admin",
            sender_name="admin",
            text="你好",
        )
    )
    # Long-term memory still injected, prior turn "记住了吗" dropped
    msgs_after_new = str(provider.calls[-1]["messages"])
    assert "蓝莓派" in msgs_after_new
    assert "记住了吗" not in msgs_after_new

    # /forget 1 deletes memory AND advances context_version so old turns vanish too
    rt.handle_event(
        InboundEvent(
            event_id="e5",
            conversation_id="wxid_admin",
            is_group=False,
            sender_id="wxid_admin",
            sender_name="admin",
            text="/forget 1",
        )
    )
    rt.handle_event(
        InboundEvent(
            event_id="e6",
            conversation_id="wxid_admin",
            is_group=False,
            sender_id="wxid_admin",
            sender_name="admin",
            text="现在还记得什么？",
        )
    )
    msgs_after_forget = str(provider.calls[-1]["messages"])
    assert "蓝莓派" not in msgs_after_forget
    assert "你好" not in msgs_after_forget


def test_ambiguous_member_nickname_rejected(tmp_path: Path) -> None:
    rt, _ = _make_runtime(tmp_path)
    rt.set_group_enabled("g1@chatroom", True, display_name="重名测试群")

    for idx, uid in enumerate(("wxid_u1", "wxid_u2"), start=1):
        rt.handle_event(
            InboundEvent(
                event_id=f"amb-{idx}",
                conversation_id="g1@chatroom",
                is_group=True,
                sender_id=uid,
                sender_name="小明",
                text="嗨",
                mentioned=False,
            )
        )

    res = rt.handle_event(
        InboundEvent(
            event_id="amb-mark",
            conversation_id="g1@chatroom",
            is_group=True,
            sender_id="wxid_admin",
            sender_name="admin",
            text="/记人 小明 喜欢喝咖啡",
            mentioned=True,
        )
    )
    assert "重名" in res.reply_text


def test_forget_purges_derived_assets_with_tombstone(tmp_path: Path) -> None:
    """`/forget` must atomically remove derived hippocampus assets and block resurrection."""
    db = Database(tmp_path / "agent.db")
    scope = Scope("group", "group:g1@chatroom", "g1@chatroom")
    with db.transaction() as conn:
        conn.execute(
            "INSERT INTO scopes (scope_id, scope_type, conversation_id, updated_at) VALUES (?, 'group', ?, ?)",
            (scope.scope_id, scope.conversation_id, 1000.0),
        )
        ep = conn.execute(
            "INSERT INTO episode_summaries (scope_id, period_start, period_end, summary, source_event_ids_json, created_at, updated_at) VALUES (?, 1, 2, '合成事件', '[\"evt-r1\"]', 2, 2)",
            (scope.scope_id,),
        )
        conn.execute(
            "INSERT INTO member_profiles (scope_id, subject_id, display_name, profile_text, familiarity, source_event_ids_json, updated_at) VALUES (?, 'u1', '合成测试用户 A', '合成画像', 1, '[\"evt-r1\"]', 2)",
            (scope.scope_id,),
        )
        st = conn.execute(
            "INSERT INTO expression_styles (scope_id, situation, style, source_event_ids_json, created_at, updated_at) VALUES (?, '合成情境', '合成风格', '[\"evt-r1\"]', 2, 2)",
            (scope.scope_id,),
        )
        for asset_type, asset_id in (
            ("episode", str(ep.lastrowid)),
            ("profile", "u1"),
            ("style", str(st.lastrowid)),
        ):
            conn.execute(
                "INSERT INTO derived_sources (scope_id, asset_type, asset_id, source_event_id) VALUES (?, ?, ?, 'evt-r1')",
                (scope.scope_id, asset_type, asset_id),
            )
        # A second group must never be touched by this scope's forget.
        conn.execute(
            "INSERT INTO member_profiles (scope_id, subject_id, display_name, profile_text, familiarity, source_event_ids_json, updated_at) VALUES ('group:g2@chatroom', 'u1', '合成测试用户 A', '另一个群画像', 1, '[\"evt-x\"]', 2)"
        )

    mem = ScopedMemory(db, scope)
    item = mem.add("合成记忆", subject_id="u1", category="member_trait", source_event_id="evt-r1")
    ok, new_version = mem.forget(item.id)
    assert ok and new_version == 2

    with db.read() as conn:
        tomb = conn.execute(
            "SELECT 1 FROM forgotten_sources WHERE scope_id = ? AND source_event_id = 'evt-r1'",
            (scope.scope_id,),
        ).fetchone()
        assert tomb is not None
        for table in ("episode_summaries", "member_profiles", "expression_styles", "derived_sources"):
            assert conn.execute(
                f"SELECT COUNT(*) FROM {table} WHERE scope_id = ?", (scope.scope_id,)
            ).fetchone()[0] == 0
        other = conn.execute(
            "SELECT profile_text FROM member_profiles WHERE scope_id = 'group:g2@chatroom'"
        ).fetchone()
        assert other["profile_text"] == "另一个群画像"

    # A tombstoned source can never be re-attached to new memory.
    try:
        mem.add("复活尝试", subject_id="u1", category="member_trait", source_event_id="evt-r1")
    except ValueError as exc:
        assert str(exc) == "source_event_forgotten"
    else:  # pragma: no cover - explicit failure if resurrection is allowed
        raise AssertionError("forgotten source was resurrected")
    db.close()
