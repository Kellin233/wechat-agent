"""Minimal, budget-bounded AgentLoop with native Tool Calling.

Enforces three independent budgets:
- `max_model_turns`: maximum provider calls per user turn
- `max_tool_calls`: maximum total tool executions per user turn (blocks parallel fan-out abuse)
- `turn_timeout_s`: wall-clock deadline for the entire turn
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import httpx

from wechat_agent.config import AgentConfig
from wechat_agent.core.tools import ToolContext, ToolRegistry
from wechat_agent.memory.service import ScopedMemory
from wechat_agent.providers.base import LLMProvider
from wechat_agent.storage.db import Database
from wechat_agent.types import Actor, OutboundItem, Scope


@dataclass(frozen=True)
class ToolCallTrace:
    """Structured 4-stage tool execution trace: requested -> authorized/denied -> executed -> ok/error."""

    call_id: str
    tool_name: str
    arguments: dict[str, Any]
    requested: bool = True
    authorized: bool = False
    deny_reason: str = ""
    executed: bool = False
    ok: bool = False
    error: str = ""
    result_summary: str = ""
    duration_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "call_id": self.call_id,
            "tool_name": self.tool_name,
            "arguments": dict(self.arguments),
            "requested": self.requested,
            "authorized": self.authorized,
            "deny_reason": self.deny_reason,
            "executed": self.executed,
            "ok": self.ok,
            "error": self.error,
            "result_summary": self.result_summary,
            "duration_ms": round(self.duration_ms, 2),
        }


TraceSink = Callable[[ToolCallTrace], None]


@dataclass(frozen=True)
class LoopResult:
    final_text: str
    outbound_items: tuple[OutboundItem, ...]
    turn_messages: tuple[dict[str, Any], ...]
    model_turns: int
    tool_calls_executed: int
    tool_traces: tuple[ToolCallTrace, ...] = ()
    input_tokens: int = 0
    output_tokens: int = 0


class AgentLoop:
    def __init__(
        self,
        *,
        provider: LLMProvider,
        registry: ToolRegistry,
        db: Database,
        config: AgentConfig | None = None,
        max_model_turns: int = 4,
        max_tool_calls: int = 6,
        turn_timeout_s: float = 45.0,
        trace_sink: TraceSink | None = None,
    ) -> None:
        self._provider = provider
        self._registry = registry
        self._db = db
        self._config = config
        self._max_model_turns = max(1, int(max_model_turns))
        self._max_tool_calls = max(0, int(max_tool_calls))
        self._turn_timeout_s = max(5.0, float(turn_timeout_s))
        self._trace_sink = trace_sink

    def run(
        self,
        *,
        scope: Scope,
        actor: Actor,
        memory: ScopedMemory,
        instructions: str,
        messages: Sequence[dict[str, Any]],
        persisted_user_message: dict[str, Any],
        event_id: str = "",
        trace_sink: TraceSink | None = None,
        allow_tools: bool = True,
        mounted_tools: frozenset[str] = frozenset(),
        voice_input: bool = False,
    ) -> LoopResult:
        deadline = time.monotonic() + self._turn_timeout_s
        working_messages: list[dict[str, Any]] = list(messages)
        turn_messages: list[dict[str, Any]] = [persisted_user_message]
        collected_media: list[OutboundItem] = []
        traces: list[ToolCallTrace] = []
        active_sink = trace_sink or self._trace_sink
        active_mounted: set[str] = set(mounted_tools)

        allowed_schemas = (
            self._registry.llm_tool_schemas(
                scope=scope,
                actor=actor,
                db=self._db,
                mounted_tools=frozenset(active_mounted),
            )
            if allow_tools
            else ()
        )
        model_turns = 0
        tool_calls_used = 0
        total_input_tokens = 0
        total_output_tokens = 0
        final_text = ""
        last_tool_summary = ""
        findings: list[str] = []
        synthesis_reserve_s = 6.0

        def partial_reply() -> str:
            return "本轮查询未完成，先给你已查到的内容：\n" + "\n\n".join(findings[-2:])

        for _ in range(self._max_model_turns):
            remaining = deadline - time.monotonic()
            if remaining <= 1.0:
                if not final_text:
                    if collected_media:
                        final_text = last_tool_summary.strip() or (
                            f"本轮时间预算已用完，已保留 {len(collected_media)} 项图片/文件产物，"
                            "剩余内容尚未完成。"
                        )
                    else:
                        final_text = partial_reply() if findings else "刚才处理超时了，请再发一次试试～"
                    turn_messages.append({"role": "assistant", "content": final_text})
                break

            # If tool budget is exhausted, strip tools so the model produces a final answer
            tools_for_call = allowed_schemas if tool_calls_used < self._max_tool_calls else ()
            if findings and remaining < synthesis_reserve_s:
                tools_for_call = ()
            try:
                resp = self._provider.chat(
                    instructions=instructions,
                    messages=working_messages,
                    tools=tools_for_call,
                    timeout_s=min(remaining, 35.0),
                    session_key=scope.scope_id,
                )
            except Exception as exc:
                if findings and not collected_media and isinstance(exc, (TimeoutError, httpx.TimeoutException)):
                    final_text = partial_reply()
                    turn_messages.append({"role": "assistant", "content": final_text})
                    break
                if collected_media:
                    final_text = last_tool_summary.strip() or (
                        f"本轮模型响应超时，已保留 {len(collected_media)} 项图片/文件产物，"
                        "剩余内容尚未完成。"
                    )
                    break
                raise
            model_turns += 1
            total_input_tokens += int(resp.input_tokens or 0)
            total_output_tokens += int(resp.output_tokens or 0)

            if not resp.tool_calls:
                final_text = resp.content.strip()
                if final_text:
                    turn_messages.append({"role": "assistant", "content": final_text})
                break

            # Record assistant message with tool_calls (must always be paired with tool results)
            assistant_tc_msg: dict[str, Any] = {
                "role": "assistant",
                "content": resp.content or "",
                "tool_calls": [
                    {
                        "id": tc.call_id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": json.dumps(tc.arguments, ensure_ascii=False),
                        },
                    }
                    for tc in resp.tool_calls
                ],
            }
            working_messages.append(assistant_tc_msg)
            turn_messages.append(assistant_tc_msg)

            for tc in resp.tool_calls:
                t0 = time.monotonic()
                authorized = False
                deny_reason = ""
                executed = False
                call_ok = False
                call_error = ""
                result_summary = ""

                if tc.name == "send_voice" and (
                    "send_voice" not in mounted_tools or collected_media or len(resp.tool_calls) != 1
                ):
                    deny_reason = call_error = "请用文字回复，语音不可用或已有其他消息。"
                    payload = {"ok": False, "error": deny_reason}
                elif voice_input and (
                    tc.name in {"forget", "run_code", "new_session", "save_self_preference"}
                    or (self._registry.get(tc.name) is not None and self._registry.get(tc.name).admin_only)
                    or tc.name in {"remember", "remember_group", "remember_member", "persona"}
                    or tc.name.startswith(("delete_", "grant_", "revoke_", "toggle_", "update_"))
                    or (tc.name == "reminder" and tc.arguments.get("action") not in ("add", "list"))
                    or (tc.name == "memory" and tc.arguments.get("action") != "list")
                ):
                    deny_reason = call_error = "敏感操作需要本人重新发送文字指令。"
                    payload = {"ok": False, "error": deny_reason}
                elif not allow_tools:
                    deny_reason = "tools_disabled_for_turn"
                    call_error = deny_reason
                    payload: dict[str, Any] = {"ok": False, "error": deny_reason}
                elif tool_calls_used >= self._max_tool_calls:
                    deny_reason = "tool_call_budget_exceeded"
                    call_error = deny_reason
                    payload = {"ok": False, "error": deny_reason}
                elif findings and tc.name in {"web_search", "read_url"} and deadline - t0 < synthesis_reserve_s:
                    deny_reason = call_error = "turn_timeout_exceeded"
                    payload = {"ok": False, "error": deny_reason}
                elif time.monotonic() >= deadline:
                    deny_reason = "turn_timeout_exceeded"
                    call_error = deny_reason
                    payload = {"ok": False, "error": deny_reason}
                else:
                    spec = self._registry.get(tc.name)
                    if spec is None:
                        deny_reason = f"unknown_tool:{tc.name}"
                        call_error = deny_reason
                        payload = {"ok": False, "error": deny_reason}
                    else:
                        # Auto-mount a declared skill-scoped LLM tool if the model invokes it directly
                        # (e.g. on a follow-up turn like "draw another one" after using it previously).
                        # Never bypasses admin_only, expose_to_llm, disabled_tools, or allow_tools=False.
                        if (
                            allow_tools
                            and spec.expose_to_llm
                            and spec.skill_scoped
                            and not spec.admin_only
                            and tc.name not in active_mounted
                        ):
                            active_mounted.add(tc.name)
                            allowed_schemas = self._registry.llm_tool_schemas(
                                scope=scope,
                                actor=actor,
                                db=self._db,
                                mounted_tools=frozenset(active_mounted),
                            )
                        ok, reason = self._registry.check_authorized(
                            spec,
                            scope=scope,
                            actor=actor,
                            source="llm",
                            db=self._db,
                            mounted_tools=frozenset(active_mounted),
                        )
                        if not ok:
                            deny_reason = reason
                            call_error = reason
                            payload = {"ok": False, "error": reason}
                        else:
                            authorized = True
                            tool_calls_used += 1
                            ctx = ToolContext(
                                scope=scope,
                                actor=actor,
                                memory=memory,
                                db=self._db,
                                registry=self._registry,
                                source="llm",
                                config=self._config,
                                provider=self._provider,
                                event_id=event_id,
                                deadline_monotonic=deadline,
                            )
                            try:
                                executed = True
                                result = spec.handler(ctx, dict(tc.arguments))
                                call_ok = bool(result.ok)
                                result_summary = result.llm_summary or result.display_text
                                if result_summary:
                                    last_tool_summary = result_summary
                                if result.ok and tc.name in {"web_search", "read_url"} and result.display_text:
                                    # Only user-facing web results, never internal tool payloads or memory.
                                    snippet = result.display_text.strip().replace("@", "＠")[:420]
                                    if snippet and snippet not in findings:
                                        findings.append(snippet)
                                if result.outbound_media:
                                    collected_media.extend(result.outbound_media)
                                # If `read_skill` activates a skill with declared tools, mount them for next turns
                                if (
                                    allow_tools
                                    and tc.name == "read_skill"
                                    and result.ok
                                    and isinstance(result.data, dict)
                                ):
                                    new_tools = result.data.get("mounted_tools")
                                    if isinstance(new_tools, list):
                                        added = False
                                        for tname in new_tools:
                                            if isinstance(tname, str) and tname.strip() and tname.strip() not in active_mounted:
                                                active_mounted.add(tname.strip())
                                                added = True
                                        if added:
                                            allowed_schemas = self._registry.llm_tool_schemas(
                                                scope=scope,
                                                actor=actor,
                                                db=self._db,
                                                mounted_tools=frozenset(active_mounted),
                                            )
                                payload = {
                                    "ok": result.ok,
                                    "summary": result_summary,
                                    "data": result.data,
                                }
                                if not result.ok and result.error:
                                    call_error = result.error
                                    payload["error"] = result.error
                            except Exception as exc:
                                call_ok = False
                                call_error = f"tool_exception:{exc}"
                                payload = {"ok": False, "error": call_error}

                trace = ToolCallTrace(
                    call_id=tc.call_id,
                    tool_name=tc.name,
                    arguments=dict(tc.arguments),
                    requested=True,
                    authorized=authorized,
                    deny_reason=deny_reason,
                    executed=executed,
                    ok=call_ok,
                    error=call_error,
                    result_summary=result_summary[:300],
                    duration_ms=(time.monotonic() - t0) * 1000.0,
                )
                traces.append(trace)
                if active_sink is not None:
                    try:
                        active_sink(trace)
                    except Exception:
                        # Observer failure must never abort a committed tool execution or turn persist
                        pass

                tool_msg = {
                    "role": "tool",
                    "tool_call_id": tc.call_id,
                    "content": json.dumps(payload, ensure_ascii=False),
                }
                working_messages.append(tool_msg)
                turn_messages.append(tool_msg)
            if any(item.kind == "voice" for item in collected_media):
                final_text = "\n".join(item.text for item in collected_media)
                turn_messages.append({"role": "assistant", "content": final_text})
                break
        else:
            # Exhausted max_model_turns while still requesting tools; force clean text fallback
            if not final_text:
                final_text = partial_reply() if findings else "工具调用达到上限，先帮你收个尾：如需进一步查询可以再告诉我～"
                turn_messages.append({"role": "assistant", "content": final_text})

        outbound: list[OutboundItem] = []
        if final_text and not any(it.kind == "voice" for it in collected_media):
            outbound.append(OutboundItem(kind="text", text=final_text))
        outbound.extend(collected_media)

        return LoopResult(
            final_text=final_text,
            outbound_items=tuple(outbound),
            turn_messages=tuple(turn_messages),
            model_turns=model_turns,
            tool_calls_executed=tool_calls_used,
            tool_traces=tuple(traces),
            input_tokens=total_input_tokens,
            output_tokens=total_output_tokens,
        )
