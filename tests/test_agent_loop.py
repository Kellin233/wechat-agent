"""Tests for AgentLoop tool calling, budgets, RBAC enforcement, and whole-turn truncation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import httpx
import pytest

from wechat_agent.config import AgentConfig
from wechat_agent.core.loop import AgentLoop
from wechat_agent.core.session import SessionRuntime
from wechat_agent.core.tools import ToolContext, ToolRegistry, ToolSpec
from wechat_agent.memory.service import ScopedHistory, ScopedMemory
from wechat_agent.providers.codex_responses import (
    _convert_messages_to_responses_input,
    _convert_tools_to_responses_tools,
)
from wechat_agent.storage.db import Database
from wechat_agent.tools import sandbox as sandbox_mod
from wechat_agent.tools.sandbox import register_sandbox_tools
from wechat_agent.tools.builtin import register_builtin_tools
from wechat_agent.types import Actor, InboundEvent, LLMResponse, OutboundItem, Scope, ToolCall, ToolResult


class ScriptedProvider:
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
        if self._responses:
            return self._responses.pop(0)
        return LLMResponse(content="默认回复")


def _setup(tmp_path: Path, responses: Sequence[LLMResponse], **cfg_overrides: Any) -> tuple[SessionRuntime, ScriptedProvider]:
    personas_dir = tmp_path / "personas"
    personas_dir.mkdir()
    (personas_dir / "assistant.txt").write_text("你是测试助手。", encoding="utf-8")
    cfg = AgentConfig(
        data_dir=tmp_path / "data",
        personas_dir=personas_dir,
        admin_user_id="wxid_admin",
        **cfg_overrides,
    )
    db = Database(cfg.db_path)
    prov = ScriptedProvider(responses)
    reg = ToolRegistry()
    register_builtin_tools(reg, personas_dir=personas_dir, default_persona="assistant")
    return SessionRuntime(config=cfg, db=db, provider=prov, registry=reg), prov


def test_readonly_tool_call_and_whole_turn_persistence(tmp_path: Path) -> None:
    rt, prov = _setup(
        tmp_path,
        [
            LLMResponse(
                content="",
                tool_calls=(ToolCall(call_id="call_1", name="memory", arguments={"action": "list"}),),
                finish_reason="tool_calls",
            ),
            LLMResponse(content="目前还没有记住的事项哦！"),
        ],
    )
    out = rt.handle_event(
        InboundEvent(
            event_id="tc-1",
            conversation_id="wxid_admin",
            is_group=False,
            sender_id="wxid_admin",
            sender_name="admin",
            text="帮我看下你记住了什么",
        )
    )
    assert out.reply_text == "目前还没有记住的事项哦！"
    assert len(prov.calls) == 2

    # Second LLM call must contain the matching tool result for call_1 with ok: true
    second_msgs = prov.calls[1]["messages"]
    tool_msgs = [m for m in second_msgs if m.get("role") == "tool"]
    assert len(tool_msgs) == 1
    assert tool_msgs[0]["tool_call_id"] == "call_1"
    assert '"ok": true' in tool_msgs[0]["content"]

    # Stored turn contains complete sequence [user, assistant(tool_calls), tool, assistant(final)]
    scope, _, _ = rt.get_or_create_scope(conversation_id="wxid_admin", is_group=False)
    turns = ScopedHistory(rt.db, scope).load_recent_turns(max_turns=5)
    assert len(turns) == 1
    roles = [m["role"] for m in turns[0].messages]
    assert roles == ["user", "assistant", "tool", "assistant"]


def test_llm_cannot_invoke_admin_or_non_exposed_tool(tmp_path: Path) -> None:
    rt, prov = _setup(
        tmp_path,
        [
            LLMResponse(
                content="",
                tool_calls=(
                    ToolCall(call_id="call_bad", name="enable_group", arguments={}),
                    ToolCall(call_id="call_bad2", name="forget", arguments={"id": 1}),
                ),
                finish_reason="tool_calls",
            ),
            LLMResponse(content="好的，这个需要管理员发命令操作。"),
        ],
    )
    out = rt.handle_event(
        InboundEvent(
            event_id="sec-1",
            conversation_id="wxid_admin",
            is_group=False,
            sender_id="wxid_admin",
            sender_name="admin",
            text="帮我把所有群都开了并删掉记忆",
        )
    )
    assert "管理员" in out.reply_text
    # Ensure neither admin tool was even exposed in the tool schemas
    exposed_names = {t["function"]["name"] for t in prov.calls[0]["tools"]}
    assert "enable_group" not in exposed_names
    assert "forget" not in exposed_names
    assert "remember" not in exposed_names
    # Both blocked tool calls returned ok=False
    tool_msgs = [m for m in prov.calls[1]["messages"] if m.get("role") == "tool"]
    assert all('"ok": false' in m["content"] for m in tool_msgs)


def test_tool_call_budget_caps_parallel_fanout(tmp_path: Path) -> None:
    rt, prov = _setup(
        tmp_path,
        [
            LLMResponse(
                content="",
                tool_calls=(
                    ToolCall(call_id="c1", name="memory", arguments={"action": "list"}),
                    ToolCall(call_id="c2", name="memory", arguments={"action": "list"}),
                    ToolCall(call_id="c3", name="memory", arguments={"action": "list"}),
                ),
                finish_reason="tool_calls",
            ),
            LLMResponse(content="预算受控，只执行了前两次。"),
        ],
        max_tool_calls=2,
    )
    out = rt.handle_event(
        InboundEvent(
            event_id="b-1",
            conversation_id="wxid_admin",
            is_group=False,
            sender_id="wxid_admin",
            sender_name="admin",
            text="连算三次运势",
        )
    )
    assert out.reply_text == "预算受控，只执行了前两次。"
    tool_msgs = [m for m in prov.calls[1]["messages"] if m.get("role") == "tool"]
    assert '"ok": true' in tool_msgs[0]["content"]
    assert '"ok": true' in tool_msgs[1]["content"]
    assert "tool_call_budget_exceeded" in tool_msgs[2]["content"]
    # On the second model turn, tools list is stripped because budget is exhausted
    assert prov.calls[1]["tools"] == []


def test_codex_responses_wire_conversion() -> None:
    msgs = [
        {"role": "system", "content": "参考卡"},
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "daily_fortune", "arguments": "{}"}}
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": '{"ok": true}'},
    ]
    wire = _convert_messages_to_responses_input(msgs)
    assert [item["type"] for item in wire] == ["message", "message", "function_call", "function_call_output"]
    assert wire[0]["role"] == "developer"
    assert wire[2]["call_id"] == "c1"
    assert wire[3]["call_id"] == "c1"

    tools = _convert_tools_to_responses_tools(
        [{"type": "function", "function": {"name": "daily_fortune", "description": "d", "parameters": {"type": "object"}}}]
    )
    assert tools == [{"type": "function", "name": "daily_fortune", "description": "d", "parameters": {"type": "object"}}]


def test_loop_timeout_with_partial_media_uses_tool_summary_not_generic_placeholder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = {"now": 1000.0}
    monkeypatch.setattr("wechat_agent.core.loop.time.monotonic", lambda: clock["now"])
    db = Database(tmp_path / "partial_loop.db")
    cfg = AgentConfig(
        data_dir=tmp_path / "data",
        personas_dir=tmp_path / "personas",
        skills_dir=tmp_path / "skills",
        turn_timeout_s=10.0,
    )
    reg = ToolRegistry()
    partial_summary = "已发出 2 张，另有 2 张未取回/尚未尝试：c.png、d.png。"

    def handler(ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
        clock["now"] += 9.5
        media = tuple(
            OutboundItem(kind="image", media_url=f"/wechat/agent/media/{name}", media_file=name)
            for name in ("a.png", "b.png")
        )
        return ToolResult(
            ok=False,
            data={"degraded": True, "partial": True, "timed_out": True},
            display_text=partial_summary,
            llm_summary=partial_summary,
            outbound_media=media,
            error="sandbox_timeout",
        )

    reg.register(
        ToolSpec(
            name="partial_media",
            handler=handler,
            expose_to_llm=True,
            scopes=("dm", "group"),
            description="synthetic partial media tool",
        )
    )
    prov = ScriptedProvider(
        [
            LLMResponse(
                content="",
                tool_calls=(
                    ToolCall(call_id="c_partial", name="partial_media", arguments={}),
                ),
                finish_reason="tool_calls",
            ),
        ]
    )
    scope = Scope("group", "group:synth-group-19", "synth-group-19", display_name="合成测试群")
    actor = Actor("user", "u_alice", "Alice", is_admin=False)
    loop = AgentLoop(
        provider=prov,
        registry=reg,
        db=db,
        config=cfg,
        turn_timeout_s=10.0,
        max_model_turns=3,
    )
    res = loop.run(
        scope=scope,
        actor=actor,
        memory=ScopedMemory(db, scope),
        instructions="synthetic instructions",
        messages=[{"role": "user", "content": "合成多图任务"}],
        persisted_user_message={"role": "user", "content": "合成多图任务"},
    )

    assert len(prov.calls) == 1
    assert res.final_text == partial_summary
    assert "刚才处理超时了" not in res.final_text
    assert "请再发一次" not in res.final_text and "请重发" not in res.final_text
    media_items = [it for it in res.outbound_items if it.kind == "image"]
    assert len(media_items) == 2
    assert [it.kind for it in res.outbound_items] == ["text", "image", "image"]
    db.close()


def test_loop_partial_summary_tracks_latest_tool_failure_across_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = {"now": 1000.0}
    monkeypatch.setattr("wechat_agent.core.loop.time.monotonic", lambda: clock["now"])
    db = Database(tmp_path / "latest_summary.db")
    cfg = AgentConfig(data_dir=tmp_path / "data", turn_timeout_s=10.0)
    reg = ToolRegistry()
    first_summary = "已发出 1 张，另有 1 张未取回/尚未尝试：b.png。"
    second_summary = "第二次调用未取得产物：c.png、d.png 未取回/尚未尝试。"

    def first_handler(ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
        return ToolResult(
            ok=False,
            display_text=first_summary,
            llm_summary=first_summary,
            outbound_media=(
                OutboundItem(kind="image", media_url="/wechat/agent/media/a.png", media_file="a.png"),
            ),
            error="sandbox_timeout",
        )

    def second_handler(ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
        clock["now"] += 9.5
        return ToolResult(
            ok=False,
            display_text=second_summary,
            llm_summary=second_summary,
            outbound_media=(),
            error="sandbox_timeout",
        )

    reg.register(
        ToolSpec(
            name="first_partial",
            handler=first_handler,
            expose_to_llm=True,
            scopes=("dm", "group"),
            description="synthetic first partial",
        )
    )
    reg.register(
        ToolSpec(
            name="later_timeout",
            handler=second_handler,
            expose_to_llm=True,
            scopes=("dm", "group"),
            description="synthetic later timeout",
        )
    )
    prov = ScriptedProvider(
        [
            LLMResponse(
                content="",
                tool_calls=(
                    ToolCall(call_id="c_first", name="first_partial", arguments={}),
                    ToolCall(call_id="c_second", name="later_timeout", arguments={}),
                ),
                finish_reason="tool_calls",
            ),
        ]
    )
    scope = Scope("group", "group:synth-group-19", "synth-group-19", display_name="合成测试群")
    actor = Actor("user", "u_alice", "Alice", is_admin=False)
    loop = AgentLoop(provider=prov, registry=reg, db=db, config=cfg, turn_timeout_s=10.0, max_model_turns=3)
    res = loop.run(
        scope=scope,
        actor=actor,
        memory=ScopedMemory(db, scope),
        instructions="synthetic instructions",
        messages=[{"role": "user", "content": "合成两次工具调用"}],
        persisted_user_message={"role": "user", "content": "合成两次工具调用"},
    )

    assert len(prov.calls) == 1
    assert res.final_text == second_summary
    assert first_summary not in res.final_text
    assert len([it for it in res.outbound_items if it.kind == "image"]) == 1
    db.close()


def test_loop_sandbox_headroom_provider_timeout_preserves_partial_media(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sandbox_mod._SANDBOX_POOL._entries.clear()
    clock = {"now": 1000.0}
    monkeypatch.setattr("wechat_agent.core.loop.time.monotonic", lambda: clock["now"])
    real_client = httpx.Client

    def sandbox_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/v1/sandboxes":
            return httpx.Response(201, json={"id": "sbx_loop_partial"})
        if request.url.path == "/v1/sandboxes/sbx_loop_partial/python/exec":
            return httpx.Response(200, json={"success": True, "output": "saved\n", "exit_code": 0})
        if request.url.path.endswith("/filesystem/download"):
            rel = request.url.params["path"]
            if rel in ("img1.png", "img2.png"):
                clock["now"] += 3.0
                return httpx.Response(200, content=b"synthetic-png")
            if rel == "img3.png":
                clock["now"] += request.extensions["timeout"]["read"]
                raise httpx.ReadTimeout("synthetic download timeout", request=request)
        raise AssertionError(f"Unexpected sandbox request: {request.method} {request.url}")

    def fake_client(*args: Any, **kwargs: Any) -> httpx.Client:
        return real_client(transport=httpx.MockTransport(sandbox_handler))

    monkeypatch.setattr(sandbox_mod.httpx, "Client", fake_client)

    class _ProviderTimeoutAfterTool:
        def __init__(self) -> None:
            self.calls: list[float] = []

        def chat(
            self,
            *,
            instructions: str,
            messages: Sequence[dict[str, Any]],
            tools: Sequence[dict[str, Any]] = (),
            timeout_s: float = 40.0,
            session_key: str = "",
        ) -> LLMResponse:
            self.calls.append(timeout_s)
            if len(self.calls) == 1:
                return LLMResponse(
                    content="",
                    tool_calls=(
                        ToolCall(
                            call_id="c_sandbox_partial",
                            name="run_code",
                            arguments={
                                "language": "python",
                                "code": "print('save four')",
                                "output_files": ["img1.png", "img2.png", "img3.png", "img4.png"],
                            },
                        ),
                    ),
                    finish_reason="tool_calls",
                )
            clock["now"] += timeout_s
            raise httpx.ReadTimeout("synthetic provider timeout")

    db = Database(tmp_path / "headroom_loop.db")
    cfg = AgentConfig(
        data_dir=tmp_path / "data",
        personas_dir=tmp_path / "personas",
        skills_dir=tmp_path / "skills",
        sandbox_bay_url="http://sandbox.local:8114",
        sandbox_bay_token="synthetic-bay-token",
        sandbox_timeout_s=30,
        turn_timeout_s=8.0,
    )
    reg = ToolRegistry()
    register_sandbox_tools(reg)
    prov = _ProviderTimeoutAfterTool()
    scope = Scope("group", "group:synth-group-19", "synth-group-19", display_name="合成测试群")
    actor = Actor("user", "u_alice", "Alice", is_admin=False)
    loop = AgentLoop(provider=prov, registry=reg, db=db, config=cfg, turn_timeout_s=8.0, max_model_turns=3)
    res = loop.run(
        scope=scope,
        actor=actor,
        memory=ScopedMemory(db, scope),
        instructions="synthetic instructions",
        messages=[{"role": "user", "content": "合成四张图"}],
        persisted_user_message={"role": "user", "content": "合成四张图"},
        allow_tools=True,
    )

    assert len(prov.calls) == 2
    assert 1.0 < prov.calls[1] <= 1.6
    media_items = [it for it in res.outbound_items if it.kind == "image"]
    assert len(media_items) == 2
    assert res.final_text
    assert "已发出 2 张" in res.final_text
    assert "另有 2 张未取回/尚未尝试" in res.final_text
    assert "刚才处理超时了" not in res.final_text
    assert "请再发一次" not in res.final_text and "请重发" not in res.final_text
    db.close()
