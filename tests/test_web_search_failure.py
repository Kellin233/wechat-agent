"""Failure-path tests for the `web_search` tool (synthetic, network-free)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Sequence

import httpx
import pytest

from wechat_agent.config import AgentConfig
from wechat_agent.core.loop import AgentLoop
from wechat_agent.core.tools import ToolContext, ToolRegistry
from wechat_agent.memory.context import ContextBuilder
from wechat_agent.memory.service import ScopedHistory, ScopedMemory
from wechat_agent.providers.base import LLMProvider
from wechat_agent.storage.db import Database
from wechat_agent.tools import web
from wechat_agent.tools.all import register_all_tools
from wechat_agent.types import Actor, InboundEvent, LLMResponse, Scope, ToolCall

REPO_ROOT = Path(__file__).resolve().parent.parent
SYNTHETIC_KEY = "synthetic-tavily-token-issue15"
SYNTH_SCOPE_ID = "group:synth-group-15"
SYNTH_CONVERSATION_ID = "synth-group-15"
DDG_HTML = (
    '<div><a class="result__a" href="https://example.test/ddg">合成备用结果</a>'
    '<a class="result__snippet">合成摘要内容</a></div>'
)
TAVILY_JSON = {
    "results": [
        {
            "title": "合成主源结果",
            "url": "https://example.test/tavily",
            "content": "合成主源摘要",
        }
    ]
}


class _StaticProvider:
    def __init__(self, *, content: str = "合成整理答案", exc: Exception | None = None) -> None:
        self.content = content
        self.exc = exc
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
            {"instructions": instructions, "messages": list(messages), "timeout_s": timeout_s}
        )
        if self.exc is not None:
            raise self.exc
        return LLMResponse(content=self.content)


class _PolicyAwareLoopProvider:
    """First turn calls web_search; second turn verifies the degraded tool message + policy."""

    def __init__(self) -> None:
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
            {"instructions": instructions, "messages": list(messages), "tools": list(tools)}
        )
        if len(self.calls) == 1:
            return LLMResponse(
                content="",
                tool_calls=(
                    ToolCall(
                        call_id="call_ws_1",
                        name="web_search",
                        arguments={"query": "合成测试问题"},
                    ),
                ),
                finish_reason="tool_calls",
            )
        tool_msgs = [m for m in messages if m.get("role") == "tool"]
        assert len(tool_msgs) == 1
        payload = json.loads(tool_msgs[0]["content"])
        assert payload["ok"] is False
        assert "联网检索暂不可用" in payload["summary"]
        assert "群聊传闻" in instructions
        assert "已证实" in instructions
        return LLMResponse(
            content=f"{payload['summary']}（阶段：{payload['data']['stage']}）"
        )


def _make_ctx(tmp_path: Path, *, provider: LLMProvider | None = None) -> ToolContext:
    db = Database(tmp_path / "agent.db")
    cfg = AgentConfig(
        data_dir=tmp_path / "data",
        personas_dir=REPO_ROOT / "personas",
        skills_dir=REPO_ROOT / "skills",
    )
    scope = Scope("group", SYNTH_SCOPE_ID, SYNTH_CONVERSATION_ID, display_name="合成测试群")
    actor = Actor("user", "u_alice", "Alice", is_admin=False)
    reg = ToolRegistry()
    register_all_tools(reg, config=cfg)
    return ToolContext(
        scope=scope,
        actor=actor,
        memory=ScopedMemory(db, scope),
        db=db,
        registry=reg,
        source="llm",
        config=cfg,
        provider=provider or _StaticProvider(),
    )


def _build_system_instructions(db: Database, scope: Scope, actor: Actor) -> str:
    builder = ContextBuilder(REPO_ROOT / "personas", skills_dir=REPO_ROOT / "skills")
    built = builder.build_context(
        scope=scope,
        actor=actor,
        event=InboundEvent(
            "e_ws_synth",
            scope.conversation_id,
            scope.scope_type == "group",
            actor.user_id,
            actor.display_name,
            "合成测试问题",
            True,
        ),
        persona_name="klee",
        memory=ScopedMemory(db, scope),
        history=ScopedHistory(db, scope),
    )
    return built.system_instructions


def _install_transport(
    monkeypatch: pytest.MonkeyPatch, handler: Callable[[httpx.Request], httpx.Response]
) -> None:
    def _client(**kwargs: Any) -> httpx.Client:
        allowed = {k: v for k, v in kwargs.items() if k in {"timeout", "follow_redirects"}}
        return httpx.Client(transport=httpx.MockTransport(handler), **allowed)

    monkeypatch.setattr(web, "_make_http_client", _client)
    monkeypatch.setattr(web, "_sleep", lambda _seconds: None)


def _fake_clock(monkeypatch: pytest.MonkeyPatch, start: float = 1000.0) -> dict[str, float]:
    clock = {"now": start}

    def _advance(seconds: float) -> None:
        clock["now"] += seconds

    monkeypatch.setattr(web, "_now", lambda: clock["now"])
    monkeypatch.setattr(web, "_sleep", _advance)
    return clock


def test_tavily_exception_falls_back_to_duckduckgo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TAVILY_API_KEY", SYNTHETIC_KEY)
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        host = request.url.host
        calls.append(host)
        if host == "api.tavily.com":
            raise httpx.ReadTimeout("synthetic timeout", request=request)
        if host == "html.duckduckgo.com":
            return httpx.Response(200, text=DDG_HTML)
        raise AssertionError(f"unexpected host {host}")

    _install_transport(monkeypatch, handler)
    provider = _StaticProvider(content="基于备用源的合成答案")
    ctx = _make_ctx(tmp_path, provider=provider)
    res = web._h_web_search(ctx, {"query": "合成测试问题"})

    assert res.ok is True
    assert res.data["provider"] == "duckduckgo"
    assert res.data["degraded"] is True
    assert res.data["providers_tried"] == ["tavily", "duckduckgo"]
    assert calls.count("html.duckduckgo.com") == 1
    assert len(calls) <= 4
    assert "基于备用源的合成答案" in res.llm_summary
    assert "已检索" not in res.llm_summary
    assert "已查证" not in res.llm_summary


@pytest.mark.parametrize(
    "tavily_mode",
    ["empty_results", "http_500", "bad_json", "no_results_field"],
)
def test_tavily_unusable_200_or_http_error_falls_back_to_duckduckgo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tavily_mode: str
) -> None:
    monkeypatch.setenv("TAVILY_API_KEY", SYNTHETIC_KEY)
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        host = request.url.host
        calls.append(host)
        if host == "api.tavily.com":
            if tavily_mode == "http_500":
                return httpx.Response(500, json={"detail": "synthetic upstream error"})
            if tavily_mode == "bad_json":
                return httpx.Response(200, text="not-json")
            if tavily_mode == "empty_results":
                return httpx.Response(200, json={"results": []})
            return httpx.Response(200, json={"answer": "no results key"})
        if host == "html.duckduckgo.com":
            return httpx.Response(200, text=DDG_HTML)
        raise AssertionError(f"unexpected host {host}")

    _install_transport(monkeypatch, handler)
    ctx = _make_ctx(tmp_path)
    res = web._h_web_search(ctx, {"query": "合成测试问题"})

    assert res.ok is True
    assert res.data["provider"] == "duckduckgo"
    assert res.data["degraded"] is True
    assert calls.count("html.duckduckgo.com") == 1
    assert len(calls) <= 4


def test_both_sources_fail_returns_structured_degraded_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TAVILY_API_KEY", SYNTHETIC_KEY)
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        host = request.url.host
        calls.append(host)
        if host == "api.tavily.com":
            return httpx.Response(503, json={"detail": SYNTHETIC_KEY})
        if host == "html.duckduckgo.com":
            return httpx.Response(429, text="rate limited")
        raise AssertionError(f"unexpected host {host}")

    _install_transport(monkeypatch, handler)
    provider = _StaticProvider()
    ctx = _make_ctx(tmp_path, provider=provider)
    res = web._h_web_search(ctx, {"query": "合成测试问题"})

    assert res.ok is False
    assert res.error
    assert res.data["degraded"] is True
    assert res.data["stage"] == "search"
    assert res.data["providers_tried"] == ["tavily", "duckduckgo"]
    assert isinstance(res.data["attempts"], int)
    assert 2 <= res.data["attempts"] <= 4
    assert calls.count("api.tavily.com") <= 2
    assert calls.count("html.duckduckgo.com") <= 2
    assert len(calls) <= 4
    assert provider.calls == []
    combined = res.display_text + "\n" + res.llm_summary + "\n" + json.dumps(res.data, ensure_ascii=False)
    assert "联网检索暂不可用" in res.display_text
    assert "联网检索暂不可用" in res.llm_summary
    assert "已检索" not in combined
    assert "已查证" not in combined
    assert SYNTHETIC_KEY not in combined
    assert "合成测试问题" in res.display_text


def test_duckduckgo_challenge_page_is_failure_without_tavily_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.host)
        if request.url.host == "html.duckduckgo.com":
            return httpx.Response(
                200,
                text="<html><body>Unfortunately, bots use DuckDuckGo too. anomaly challenge</body></html>",
            )
        if request.url.host == "cn.bing.com":
            return httpx.Response(200, text="not an RSS feed")
        raise AssertionError(f"unexpected host {request.url.host}")

    _install_transport(monkeypatch, handler)
    ctx = _make_ctx(tmp_path)
    res = web._h_web_search(ctx, {"query": "合成测试问题"})

    assert res.ok is False
    assert res.data["degraded"] is True
    assert res.data["providers_tried"] == ["duckduckgo", "bing"]
    assert res.data["attempts"] == 2
    assert calls == ["html.duckduckgo.com", "cn.bing.com"]
    assert "联网检索暂不可用" in res.llm_summary
    assert "已检索" not in res.llm_summary


def test_provider_chat_failure_is_captured_as_summary_degraded_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TAVILY_API_KEY", SYNTHETIC_KEY)
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.host)
        if request.url.host == "api.tavily.com":
            return httpx.Response(200, json=TAVILY_JSON)
        raise AssertionError(f"unexpected host {request.url.host}")

    _install_transport(monkeypatch, handler)
    provider = _StaticProvider(exc=RuntimeError("synthetic provider secret detail"))
    ctx = _make_ctx(tmp_path, provider=provider)
    res = web._h_web_search(ctx, {"query": "合成测试问题"})

    assert res.ok is False
    assert res.error == "summary_failed"
    assert res.data["degraded"] is True
    assert res.data["stage"] == "summary"
    assert res.data["providers_tried"] == ["tavily"]
    assert res.data["attempts"] == 1
    assert res.data["provider"] == "tavily"
    assert "联网检索暂不可用" in res.llm_summary
    assert "整理摘要失败" in res.llm_summary
    assert "已从 tavily 取得 1 条搜索结果" in res.llm_summary
    assert "没有取得可用结果" not in res.llm_summary
    assert "synthetic provider secret detail" not in res.llm_summary
    assert "已检索" not in res.llm_summary
    assert len(calls) == 1


def test_empty_provider_summary_is_degraded_not_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TAVILY_API_KEY", SYNTHETIC_KEY)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "api.tavily.com":
            return httpx.Response(200, json=TAVILY_JSON)
        raise AssertionError(f"unexpected host {request.url.host}")

    _install_transport(monkeypatch, handler)
    provider = _StaticProvider(content="   ")
    ctx = _make_ctx(tmp_path, provider=provider)
    res = web._h_web_search(ctx, {"query": "合成测试问题"})

    assert res.ok is False
    assert res.error == "summary_failed"
    assert res.data["degraded"] is True
    assert res.data["stage"] == "summary"
    assert res.data["provider"] == "tavily"
    assert "联网检索暂不可用" in res.llm_summary
    assert "整理摘要失败" in res.llm_summary
    assert "没有取得可用结果" not in res.llm_summary
    assert "已检索" not in res.llm_summary
    assert len(provider.calls) == 1


def test_search_attempts_bounded_by_total_wall_clock_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TAVILY_API_KEY", SYNTHETIC_KEY)
    clock = _fake_clock(monkeypatch)
    calls: list[str] = []
    timeouts: list[float] = []

    def _client(**kwargs: Any) -> httpx.Client:
        timeout_s = float(kwargs.get("timeout", 0.0))
        timeouts.append(timeout_s)

        def handler(request: httpx.Request) -> httpx.Response:
            calls.append(request.url.host)
            clock["now"] += timeout_s
            raise httpx.ReadTimeout("synthetic timeout", request=request)

        return httpx.Client(
            transport=httpx.MockTransport(handler),
            timeout=timeout_s,
            follow_redirects=bool(kwargs.get("follow_redirects", False)),
        )

    monkeypatch.setattr(web, "_make_http_client", _client)
    result = web._search_web_with_fallback("合成测试问题")
    elapsed = clock["now"] - 1000.0

    assert result["ok"] is False
    assert result["degraded"] is True
    assert result["providers_tried"] == ["tavily", "duckduckgo"]
    assert result["attempts"] == len(timeouts) == len(calls) <= 4
    assert all(0 < t <= web._WEB_SEARCH_TIMEOUT_S + 1e-9 for t in timeouts)
    assert elapsed <= web.WEB_SEARCH_TOTAL_BUDGET_S + 1e-6


def test_handler_respects_turn_deadline_for_search_and_summary_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TAVILY_API_KEY", SYNTHETIC_KEY)
    clock = _fake_clock(monkeypatch)
    timeouts: list[float] = []

    def _client(**kwargs: Any) -> httpx.Client:
        timeout_s = float(kwargs.get("timeout", 0.0))
        timeouts.append(timeout_s)

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.host == "api.tavily.com":
                return httpx.Response(200, json=TAVILY_JSON)
            raise AssertionError(f"unexpected host {request.url.host}")

        return httpx.Client(
            transport=httpx.MockTransport(handler),
            timeout=timeout_s,
            follow_redirects=bool(kwargs.get("follow_redirects", False)),
        )

    monkeypatch.setattr(web, "_make_http_client", _client)
    provider = _StaticProvider()
    ctx = _make_ctx(tmp_path, provider=provider)
    ctx.deadline_monotonic = clock["now"] + 10.0
    res = web._h_web_search(ctx, {"query": "合成测试问题"})

    assert res.ok is True
    assert timeouts and timeouts[0] <= web._WEB_SEARCH_TIMEOUT_S
    assert provider.calls[0]["timeout_s"] <= 9.5
    assert provider.calls[0]["timeout_s"] < web.WEB_SEARCH_SUMMARY_TIMEOUT_S


def test_handler_turn_deadline_caps_slow_failing_search(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TAVILY_API_KEY", SYNTHETIC_KEY)
    clock = _fake_clock(monkeypatch)
    calls: list[str] = []

    def _client(**kwargs: Any) -> httpx.Client:
        timeout_s = float(kwargs.get("timeout", 0.0))

        def handler(request: httpx.Request) -> httpx.Response:
            calls.append(request.url.host)
            clock["now"] += timeout_s
            raise httpx.ReadTimeout("synthetic timeout", request=request)

        return httpx.Client(
            transport=httpx.MockTransport(handler),
            timeout=timeout_s,
            follow_redirects=bool(kwargs.get("follow_redirects", False)),
        )

    monkeypatch.setattr(web, "_make_http_client", _client)
    ctx = _make_ctx(tmp_path)
    start = clock["now"]
    turn_deadline = start + 6.0
    ctx.deadline_monotonic = turn_deadline
    res = web._h_web_search(ctx, {"query": "合成测试问题"})
    elapsed = clock["now"] - start

    assert res.ok is False
    assert res.data["stage"] == "search"
    assert res.data["attempts"] == len(calls) >= 1
    # Handler reserves 1s for final model turn, so search must stop before turn_deadline - 1s.
    assert elapsed <= (turn_deadline - start) - 1.0 + 1e-6
    assert "联网检索暂不可用" in res.llm_summary


def test_agent_loop_feeds_degraded_tool_result_back_to_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TAVILY_API_KEY", SYNTHETIC_KEY)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "api.tavily.com":
            return httpx.Response(502, text="bad gateway")
        if request.url.host == "html.duckduckgo.com":
            raise httpx.ConnectError("synthetic connect failure", request=request)
        raise AssertionError(f"unexpected host {request.url.host}")

    _install_transport(monkeypatch, handler)
    db = Database(tmp_path / "loop.db")
    cfg = AgentConfig(
        data_dir=tmp_path / "data",
        personas_dir=REPO_ROOT / "personas",
        skills_dir=REPO_ROOT / "skills",
    )
    reg = ToolRegistry()
    register_all_tools(reg, config=cfg)
    scope = Scope("group", SYNTH_SCOPE_ID, SYNTH_CONVERSATION_ID, display_name="合成测试群")
    actor = Actor("user", "u_alice", "Alice", is_admin=False)
    instructions = _build_system_instructions(db, scope, actor)
    assert "联网检索" in instructions
    assert "群聊传闻" in instructions
    assert "已证实" in instructions

    provider = _PolicyAwareLoopProvider()
    loop = AgentLoop(provider=provider, registry=reg, db=db, config=cfg)
    res = loop.run(
        scope=scope,
        actor=actor,
        memory=ScopedMemory(db, scope),
        instructions=instructions,
        messages=[{"role": "user", "content": "合成测试问题"}],
        persisted_user_message={"role": "user", "content": "合成测试问题"},
    )

    assert provider.calls[0]["instructions"] == instructions
    assert "阶段：search" in res.final_text
    assert "联网检索暂不可用" in res.final_text
    assert len(provider.calls) == 2
    tool_msgs = [m for m in provider.calls[1]["messages"] if m.get("role") == "tool"]
    assert len(tool_msgs) == 1
    assert tool_msgs[0]["tool_call_id"] == "call_ws_1"
    payload = json.loads(tool_msgs[0]["content"])
    assert payload["ok"] is False
    assert "联网检索暂不可用" in payload["summary"]
    assert payload["error"]
    assert payload["data"]["degraded"] is True
    assert payload["data"]["providers_tried"] == ["tavily", "duckduckgo"]
    assert res.tool_traces[0].ok is False
    assert res.tool_traces[0].tool_name == "web_search"
    db.close()


def test_core_policy_is_assembled_into_real_system_instructions(tmp_path: Path) -> None:
    db = Database(tmp_path / "policy.db")
    scope = Scope("group", SYNTH_SCOPE_ID, SYNTH_CONVERSATION_ID, display_name="合成测试群")
    actor = Actor("user", "u_alice", "Alice", is_admin=False)
    instructions = _build_system_instructions(db, scope, actor)

    assert "联网检索" in instructions
    assert "群聊传闻" in instructions
    assert "已证实" in instructions
    assert "web_search" not in instructions
    db.close()


def test_agent_loop_passes_deadline_and_preserves_headroom_for_final_reply(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Integration test: AgentLoop propagates deadline_monotonic and web_search leaves >1.0s headroom
    so the outer loop completes its final LLM reply instead of dropping the tool result on timeout."""
    monkeypatch.setenv("TAVILY_API_KEY", SYNTHETIC_KEY)

    clock = {"now": 1000.0}
    monkeypatch.setattr(web, "_now", lambda: clock["now"])
    monkeypatch.setattr(web, "_sleep", lambda s: clock.__setitem__("now", clock["now"] + s))
    monkeypatch.setattr("wechat_agent.core.loop.time.monotonic", lambda: clock["now"])

    seen_deadlines: list[float] = []
    orig_fallback = web._search_web_with_fallback

    def spy_fallback(query: str, *, max_results: int = 5, deadline_monotonic: float | None = None) -> dict[str, Any]:
        if deadline_monotonic is not None:
            seen_deadlines.append(deadline_monotonic)
        return orig_fallback(query, max_results=max_results, deadline_monotonic=deadline_monotonic)

    monkeypatch.setattr(web, "_search_web_with_fallback", spy_fallback)

    def make_slow_client(**kwargs: Any) -> httpx.Client:
        timeout_s = float(kwargs.get("timeout", 0.0))

        def handler(request: httpx.Request) -> httpx.Response:
            clock["now"] += timeout_s
            raise httpx.ReadTimeout("synthetic slow timeout", request=request)

        return httpx.Client(
            transport=httpx.MockTransport(handler),
            timeout=timeout_s,
            follow_redirects=bool(kwargs.get("follow_redirects", False)),
        )

    monkeypatch.setattr(web, "_make_http_client", make_slow_client)

    db = Database(tmp_path / "loop_deadline.db")
    cfg = AgentConfig(
        data_dir=tmp_path / "data",
        personas_dir=REPO_ROOT / "personas",
        skills_dir=REPO_ROOT / "skills",
    )
    reg = ToolRegistry()
    register_all_tools(reg, config=cfg)
    scope = Scope("group", SYNTH_SCOPE_ID, SYNTH_CONVERSATION_ID, display_name="合成测试群")
    actor = Actor("user", "u_alice", "Alice", is_admin=False)
    instructions = _build_system_instructions(db, scope, actor)

    provider = _PolicyAwareLoopProvider()
    loop = AgentLoop(provider=provider, registry=reg, db=db, config=cfg, turn_timeout_s=8.0)
    res = loop.run(
        scope=scope,
        actor=actor,
        memory=ScopedMemory(db, scope),
        instructions=instructions,
        messages=[{"role": "user", "content": "合成测试问题"}],
        persisted_user_message={"role": "user", "content": "合成测试问题"},
    )

    assert seen_deadlines, "AgentLoop must pass deadline_monotonic to web_search"
    # Search stopped strictly before (1000.0 + 8.0) - 1.0, leaving headroom for the final LLM reply
    assert seen_deadlines[0] <= 1000.0 + 8.0 - web.WEB_SEARCH_LOOP_HEADROOM_S + 1e-6
    assert len(provider.calls) == 2
    assert "刚才处理超时了" not in res.final_text
    assert "联网检索暂不可用" in res.final_text
    db.close()
