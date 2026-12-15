"""Prompt & Skill CI lint tests enforcing unidirectional ownership, zero tool drift,
canonical tool migration, and strict `allow_tools=False` execution guard.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Sequence

from wechat_agent.config import AgentConfig
from wechat_agent.core.loop import AgentLoop
from wechat_agent.core.skills import load_skills, render_skill_catalog
from wechat_agent.core.tools import ToolRegistry
from wechat_agent.memory.context import ContextBuilder, load_persona_text
from wechat_agent.memory.service import ScopedHistory, ScopedMemory
from wechat_agent.storage.db import Database
from wechat_agent.tools.all import register_all_tools
from wechat_agent.types import Actor, InboundEvent, LLMResponse, Scope, ToolCall

REPO_ROOT = Path(__file__).resolve().parent.parent
EXPECTED_CORE_VERBS = sorted(
    [
        "inspect_media",
        "memory",
        "read_skill",
        "read_url",
        "reminder",
        "search_history",
        "send_sticker",
        "web_search",
    ]
)
_TOOL_REF_RE = re.compile(
    r"`([a-z][a-z0-9]*(?:_[a-z0-9]+)+|[a-z][a-z0-9_]*\([^)]*\)|memory|reminder)`"
)


def _build_registry() -> ToolRegistry:
    reg = ToolRegistry()
    register_all_tools(reg, config=AgentConfig())
    return reg


def test_personas_are_pure_personality_with_zero_tool_names_or_menus() -> None:
    reg = _build_registry()
    all_tool_names = {s.name for s in reg.all_specs() if "_" in s.name or s.name in EXPECTED_CORE_VERBS}
    personas_dir = REPO_ROOT / "personas"
    persona_files = sorted(personas_dir.glob("*.md"))
    assert persona_files, "personas/*.md must exist"

    banned_menu_phrases = (
        "设提醒、",
        "出词云、",
        "画画像、",
        "玩海龟汤",
        "你想玩哪个",
        "赋权或改群策略",
        "帮查东西、看图看链接",
    )
    for p in persona_files:
        body = load_persona_text(personas_dir, p.stem)
        assert len(body) <= 900, f"{p.name} exceeds 900-char persona budget ({len(body)} chars)"
        assert "`" not in body, f"{p.name} must not contain backticks or code/tool references"
        for phrase in banned_menu_phrases:
            assert phrase not in body, f"{p.name} contains banned menu phrase: {phrase}"
        for tname in all_tool_names:
            assert tname not in body, f"{p.name} must not reference tool name '{tname}'"


def test_skills_reference_only_real_llm_exposed_tools_and_catalog_is_compact() -> None:
    reg = _build_registry()
    skills_dir = REPO_ROOT / "skills"
    specs = load_skills(skills_dir)
    assert specs, "skills/*.md must exist"

    llm_exposed = {s.name for s in reg.all_specs() if s.expose_to_llm}
    for name, spec in specs.items():
        for tname in spec.tools:
            assert tname in llm_exposed, f"Skill {name} mounts unknown or non-LLM tool '{tname}'"
        for raw_ref in _TOOL_REF_RE.findall(spec.body):
            ref = raw_ref.split("(", 1)[0]
            if ref.startswith("img_"):
                continue
            assert ref in llm_exposed, f"Skill {name} body references unknown/retired tool '{ref}'"

    catalog = render_skill_catalog(skills_dir)
    assert len(catalog.splitlines()) <= 6, f"Skill catalog exceeds 6 lines:\n{catalog}"


def test_base_tool_surface_is_exactly_eight_verbs_for_all_roles_and_scopes() -> None:
    reg = _build_registry()
    for scope in (
        Scope("group", "group:g@chatroom", "g@chatroom"),
        Scope("dm", "dm:u1", "u1"),
    ):
        for actor in (
            Actor("user", "u1", "普通群友", is_admin=False),
            Actor("user", "wxid_admin", "超管", is_admin=True),
        ):
            visible = sorted(
                t["function"]["name"]
                for t in reg.llm_tool_schemas(scope=scope, actor=actor)
            )
            assert visible == EXPECTED_CORE_VERBS, (
                f"Unexpected base tools for ({scope.scope_type}, admin={actor.is_admin}): {visible}"
            )


def test_context_py_stays_feature_agnostic_and_within_prompt_budget(tmp_path: Path) -> None:
    ctx_src = (REPO_ROOT / "wechat_agent" / "memory" / "context.py").read_text(encoding="utf-8")
    for vertical_word in ("海龟汤", "turtle_soup", "词云", "算运势", "录/看金句"):
        assert vertical_word not in ctx_src, f"context.py must stay feature-agnostic (found '{vertical_word}')"

    db = Database(tmp_path / "agent.db")
    scope = Scope("group", "group:g@chatroom", "g@chatroom", display_name="测试群")
    actor = Actor("user", "u1", "小张")
    cb = ContextBuilder(REPO_ROOT / "personas", skills_dir=REPO_ROOT / "skills")
    built = cb.build_context(
        scope=scope,
        actor=actor,
        event=InboundEvent("e1", "g@chatroom", True, "u1", "小张", "你好", True),
        persona_name="klee",
        memory=ScopedMemory(db, scope),
        history=ScopedHistory(db, scope),
    )
    assert len(built.system_instructions) <= 1500, (
        f"System instructions exceeded 1500 chars ({len(built.system_instructions)})"
    )
    db.close()


def test_system_prompt_documents_auto_merge_forward_boundary_without_new_tool(tmp_path: Path) -> None:
    """Issue #24: model must know merge-forward is an automatic platform delivery mode, not a tool."""
    db = Database(tmp_path / "merge_forward_prompt.db")
    scope = Scope(
        "group",
        "group:synth-group-24",
        "synth-group-24",
        display_name="合成测试群",
    )
    actor = Actor("user", "u_synth_24", "合成用户")
    cb = ContextBuilder(REPO_ROOT / "personas", skills_dir=REPO_ROOT / "skills")
    built = cb.build_context(
        scope=scope,
        actor=actor,
        event=InboundEvent(
            "e24",
            "synth-group-24",
            True,
            "u_synth_24",
            "合成用户",
            "你能手动合并转发指定聊天记录吗？",
            True,
        ),
        persona_name="klee",
        memory=ScopedMemory(db, scope),
        history=ScopedHistory(db, scope),
    )
    instructions = built.system_instructions
    assert "合并转发" in instructions
    assert "两张及以上图片/视频" in instructions
    assert "自动打包为合并转发" in instructions
    assert "自动投递方式" in instructions and "非工具" in instructions
    assert "不能手动创建或挑选任意记录" in instructions
    assert "被问及能力时如实说明" in instructions
    assert len(instructions) <= 1500, (
        f"System instructions exceeded 1500 chars ({len(instructions)})"
    )

    # No merge-forward LLM tool is introduced; the base verb surface stays exactly 8.
    reg = _build_registry()
    for actor_case in (
        Actor("user", "u_synth_24", "合成用户", is_admin=False),
        Actor("user", "synth_admin_24", "合成管理员", is_admin=True),
    ):
        visible = sorted(
            t["function"]["name"]
            for t in reg.llm_tool_schemas(scope=scope, actor=actor_case)
        )
        assert visible == EXPECTED_CORE_VERBS
        assert not any("merge_forward" in name or "forward" in name for name in visible)
    db.close()


def test_canonical_tool_migration_and_allow_tools_false_hard_block(tmp_path: Path) -> None:
    # 1. Verify legacy tool names in disabled_tools_json, member_grants, and lessons migrate cleanly on DB open
    db_path = tmp_path / "migrate.db"
    db1 = Database(db_path)
    with db1.transaction() as conn:
        conn.execute(
            "INSERT INTO group_settings (scope_id, conversation_id, disabled_tools_json, updated_at) VALUES (?, ?, ?, ?)",
            ("group:g1@chatroom", "g1@chatroom", json.dumps(["save_self_preference", "add_reminder"]), 1.0),
        )
        conn.execute(
            "INSERT INTO member_grants (scope_id, user_id, capability, granted_by, created_at) VALUES (?, ?, ?, ?, ?)",
            ("group:g1@chatroom", "u1", "tool:save_self_preference", "wxid_admin", 1.0),
        )
        conn.execute(
            """
            INSERT INTO lessons (lesson_key, revision, scope_id, behavior_key, tool_name, guidance, status, created_at, updated_at)
            VALUES ('k1', 1, 'global', 'preference_write', 'save_self_preference', '只记长期偏好', 'active', 1.0, 1.0)
            """
        )
    db1.close()

    db2 = Database(db_path)
    with db2.read() as conn:
        dis = json.loads(
            conn.execute("SELECT disabled_tools_json FROM group_settings WHERE scope_id = 'group:g1@chatroom'").fetchone()[0]
        )
        cap = conn.execute("SELECT capability FROM member_grants WHERE user_id = 'u1'").fetchone()[0]
        lt = conn.execute("SELECT tool_name FROM lessons WHERE lesson_key = 'k1'").fetchone()[0]
    assert dis == ["memory", "reminder"]
    assert cap == "tool:memory"
    assert lt == "memory"

    # 2. Verify allow_tools=False rejects hallucinated core tool calls at execution time (not just schema)
    class _HallucinatingProvider:
        def __init__(self) -> None:
            self.n = 0

        def chat(self, *, instructions: str, messages: Sequence[dict[str, Any]], tools: Sequence[dict[str, Any]] = (), timeout_s: float = 40.0, session_key: str = "") -> LLMResponse:
            self.n += 1
            if self.n == 1:
                assert list(tools) == []
                return LLMResponse(
                    tool_calls=(ToolCall(call_id="hal1", name="memory", arguments={"action": "save_self", "content": "越权写入"}),),
                    finish_reason="tool_calls",
                )
            return LLMResponse(content="纯聊天回复")

    reg = _build_registry()
    scope = Scope("group", "group:g2@chatroom", "g2@chatroom")
    actor = Actor("user", "u2", "群友")
    loop = AgentLoop(provider=_HallucinatingProvider(), registry=reg, db=db2)
    res = loop.run(
        scope=scope,
        actor=actor,
        memory=ScopedMemory(db2, scope),
        instructions="你是可莉",
        messages=[{"role": "user", "content": "真离谱"}],
        persisted_user_message={"role": "user", "content": "真离谱"},
        allow_tools=False,
    )
    assert res.tool_calls_executed == 0
    assert res.tool_traces[0].deny_reason == "tools_disabled_for_turn"
    with db2.read() as conn:
        assert conn.execute("SELECT COUNT(*) FROM memory_items").fetchone()[0] == 0
    db2.close()


def test_system_prompt_forbids_guessing_other_member_mention_attribution(tmp_path: Path) -> None:
    db = Database(tmp_path / "mention_attribution_prompt.db")
    scope = Scope("group", "group:synth-group-27", "synth-group-27", display_name="合成测试群")
    actor = Actor("user", "u_synth_27", "合成用户")
    cb = ContextBuilder(REPO_ROOT / "personas", skills_dir=REPO_ROOT / "skills")
    built = cb.build_context(
        scope=scope,
        actor=actor,
        event=InboundEvent(
            "e27",
            "synth-group-27",
            True,
            "u_synth_27",
            "合成用户",
            "@合成成员乙 你晚上有空吗",
            False,
            mentioned_user_ids=("u_synth_b",),
        ),
        persona_name="klee",
        memory=ScopedMemory(db, scope),
        history=ScopedHistory(db, scope),
    )
    instructions = built.system_instructions
    assert "旁听消息" in instructions and "@" in instructions
    assert "臆测" in instructions and "归因" in instructions
    assert "未确认的成员昵称" in instructions and "事实陈述" in instructions
    assert len(instructions) <= 1500
    db.close()
