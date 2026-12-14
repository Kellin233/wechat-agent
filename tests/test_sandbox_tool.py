"""Unit tests for the Shipyard Neo `run_code` sandbox tool and `code_sandbox` skill."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import httpx

from wechat_agent.config import AgentConfig
from wechat_agent.core.skills import match_triggered_skills
from wechat_agent.core.tools import ToolContext, ToolRegistry
from wechat_agent.memory.service import ScopedMemory
from wechat_agent.storage.db import Database
from wechat_agent.tools.all import register_all_tools
from wechat_agent.tools.sandbox import _SANDBOX_POOL, _h_run_code
from wechat_agent.types import Actor, Scope

REPO_ROOT = Path(__file__).resolve().parent.parent
TINY_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)


def _make_ctx(
    tmp_path: Path,
    *,
    scope_id: str = "group:g1@chatroom",
    bay_url: str = "http://sandbox.local:8114",
    bay_token: str = "test-bay-token",
) -> ToolContext:
    db = Database(tmp_path / "agent.db")
    cfg = AgentConfig(
        data_dir=tmp_path / "data",
        personas_dir=REPO_ROOT / "personas",
        skills_dir=REPO_ROOT / "skills",
        sandbox_bay_url=bay_url,
        sandbox_bay_token=bay_token,
        sandbox_ttl_s=600,
        sandbox_timeout_s=15,
    )
    reg = ToolRegistry()
    register_all_tools(reg, config=cfg)
    scope = Scope("group", scope_id, scope_id.split(":", 1)[-1], display_name="测试群")
    actor = Actor("user", "u_alice", "Alice", is_admin=False)
    mem = ScopedMemory(db, scope)
    return ToolContext(
        scope=scope,
        actor=actor,
        memory=mem,
        db=db,
        registry=reg,
        source="llm",
        config=cfg,
    )


def test_python_exec_and_inline_png_delivery(tmp_path: Path) -> None:
    _SANDBOX_POOL._entries.clear()
    calls: list[tuple[str, str, dict[str, Any]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8")) if request.content else {}
        calls.append((request.method, str(request.url.path), body))
        assert request.headers.get("Authorization") == "Bearer test-bay-token"
        if request.url.path == "/v1/sandboxes":
            return httpx.Response(201, json={"id": "sbx_group1", "status": "ready"})
        if request.url.path == "/v1/sandboxes/sbx_group1/python/exec":
            return httpx.Response(
                200,
                json={
                    "success": True,
                    "output": "42\n",
                    "error": None,
                    "execution_time_ms": 55,
                    "data": {
                        "execution_count": 1,
                        "output": {
                            "text": "42\n",
                            "images": [{"image/png": base64.b64encode(TINY_PNG).decode("ascii")}],
                        },
                    },
                },
            )
        raise AssertionError(f"Unexpected path: {request.url.path}")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    ctx = _make_ctx(tmp_path)
    res = _h_run_code(ctx, {"language": "python", "code": "print(6 * 7)"}, http_client=client)

    assert res.ok is True
    assert "42" in res.display_text
    assert len(res.outbound_media) == 1
    assert res.outbound_media[0].kind == "image"
    saved = ctx.config.media_dir / res.outbound_media[0].media_file
    assert saved.is_file()
    assert saved.read_bytes() == TINY_PNG
    assert calls[0][1] == "/v1/sandboxes"
    assert calls[1][1] == "/v1/sandboxes/sbx_group1/python/exec"


def test_scope_isolation_and_expired_sandbox_auto_recreate(tmp_path: Path) -> None:
    _SANDBOX_POOL._entries.clear()
    created_ids = ["sbx_g1_v1", "sbx_g2_v1", "sbx_g1_v2"]
    g1_exec_attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal g1_exec_attempts
        if request.url.path == "/v1/sandboxes":
            return httpx.Response(201, json={"id": created_ids.pop(0), "status": "ready"})
        if request.url.path == "/v1/sandboxes/sbx_g1_v1/python/exec":
            g1_exec_attempts += 1
            if g1_exec_attempts == 1:
                return httpx.Response(200, json={"success": True, "output": "ok1\n"})
            return httpx.Response(409, json={"error": {"code": "sandbox_expired"}})
        if request.url.path == "/v1/sandboxes/sbx_g2_v1/python/exec":
            return httpx.Response(200, json={"success": True, "output": "ok_g2\n"})
        if request.url.path == "/v1/sandboxes/sbx_g1_v2/python/exec":
            return httpx.Response(200, json={"success": True, "output": "recovered\n"})
        raise AssertionError(f"Unexpected path: {request.url.path}")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    ctx_g1 = _make_ctx(tmp_path, scope_id="group:g1@chatroom")
    ctx_g2 = _make_ctx(tmp_path, scope_id="group:g2@chatroom")

    r1 = _h_run_code(ctx_g1, {"code": "print('ok1')"}, http_client=client)
    r2 = _h_run_code(ctx_g2, {"code": "print('ok_g2')"}, http_client=client)
    r3 = _h_run_code(ctx_g1, {"code": "print('recovered')"}, http_client=client)

    assert r1.ok and "ok1" in r1.display_text
    assert r2.ok and "ok_g2" in r2.display_text
    assert r3.ok and "recovered" in r3.display_text
    assert _SANDBOX_POOL.get("group:g1@chatroom") == "sbx_g1_v2"
    assert _SANDBOX_POOL.get("group:g2@chatroom") == "sbx_g2_v1"


def test_javascript_shell_and_output_files_path_guard(tmp_path: Path) -> None:
    _SANDBOX_POOL._entries.clear()
    written_files: list[str] = []
    downloaded_paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/sandboxes":
            return httpx.Response(201, json={"id": "sbx_js", "status": "ready"})
        if request.url.path == "/v1/sandboxes/sbx_js/filesystem/files" and request.method == "PUT":
            body = json.loads(request.content.decode("utf-8"))
            written_files.append(body["path"])
            return httpx.Response(200, json={"status": "ok"})
        if request.url.path == "/v1/sandboxes/sbx_js/shell/exec":
            return httpx.Response(200, json={"success": True, "output": "hello js\n", "exit_code": 0})
        if request.url.path == "/v1/sandboxes/sbx_js/filesystem/download":
            p = request.url.params.get("path", "")
            downloaded_paths.append(p)
            return httpx.Response(200, content=TINY_PNG)
        raise AssertionError(f"Unexpected: {request.method} {request.url}")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    ctx = _make_ctx(tmp_path)
    res = _h_run_code(
        ctx,
        {
            "language": "javascript",
            "code": "console.log('hello js')",
            "output_files": ["../etc/passwd.png", "/abs.png", "chart.png"],
        },
        http_client=client,
    )

    assert res.ok is True
    assert "hello js" in res.display_text
    assert len(written_files) == 1 and written_files[0].endswith(".mjs")
    # Path traversal and absolute paths MUST be ignored; only relative chart.png downloaded
    assert downloaded_paths == ["chart.png"]
    assert len(res.outbound_media) == 1


def test_input_media_id_enforces_scope_isolation(tmp_path: Path) -> None:
    _SANDBOX_POOL._entries.clear()
    ctx_g1 = _make_ctx(tmp_path, scope_id="group:g1@chatroom")
    media_dir = ctx_g1.config.media_dir
    media_dir.mkdir(parents=True, exist_ok=True)
    img_file = media_dir / "secret_g2.png"
    img_file.write_bytes(TINY_PNG)

    with ctx_g1.db.transaction() as conn:
        conn.execute(
            """
            INSERT INTO normalized_messages (
                scope_id, event_id, sender_id, sender_name, is_bot, msg_type,
                content, media_id, media_path, source_time, created_at
            ) VALUES (?, ?, ?, ?, 0, 'image', '', ?, ?, 1000.0, 1000.0)
            """,
            ("group:g2@chatroom", "ev1", "u_bob", "Bob", "img_g2only", str(img_file)),
        )

    res = _h_run_code(ctx_g1, {"code": "print(1)", "input_media_id": "img_g2only"})
    assert res.ok is False
    assert res.error == "media_not_found_in_scope"


def test_unconfigured_sandbox_and_skill_mount(tmp_path: Path) -> None:
    ctx = _make_ctx(tmp_path, bay_url="")
    res = _h_run_code(ctx, {"code": "print(1)"})
    assert res.ok is False
    assert res.error == "sandbox_not_configured"
    # Verify secret-free & endpoint-free message
    assert "http://" not in res.display_text

    matched = match_triggered_skills(REPO_ROOT / "skills", "你不能运行程序吗？帮我跑代码画个图")
    names = [s.name for s in matched]
    assert "code_sandbox" in names
    mounted_tools = [t for s in matched for t in s.tools]
    assert "run_code" in mounted_tools

    # Natural drawing phrasings like "画个鹈鹕骑自行车" should also auto-mount run_code
    draw_matched = match_triggered_skills(REPO_ROOT / "skills", "画个鹈鹕骑自行车")
    assert "code_sandbox" in [s.name for s in draw_matched]

    # File-sending phrasings should also auto-mount run_code
    file_matched = match_triggered_skills(REPO_ROOT / "skills", "帮我写个小游戏直接发文件给我")
    assert "code_sandbox" in [s.name for s in file_matched]


def test_run_code_sends_safe_file_attachments_and_blocks_executables(tmp_path: Path) -> None:
    _SANDBOX_POOL._entries.clear()

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/v1/sandboxes":
            return httpx.Response(200, json={"id": "sbx_file"})
        if request.url.path == "/v1/sandboxes/sbx_file/python/exec":
            return httpx.Response(200, json={"success": True, "output": "ok\n", "exit_code": 0})
        if request.url.path == "/v1/sandboxes/sbx_file/filesystem/download":
            p = request.url.params.get("path", "")
            if p == "game.html":
                return httpx.Response(200, content=b"<!doctype html><h1>hi</h1>")
            if p == "data.csv":
                return httpx.Response(200, content=b"a,b\n1,2\n")
            return httpx.Response(404)
        raise AssertionError(f"Unexpected: {request.method} {request.url}")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    ctx = _make_ctx(tmp_path)
    res = _h_run_code(
        ctx,
        {
            "language": "python",
            "code": "open('game.html','w').write('<h1>hi</h1>')",
            "output_files": ["game.html", "data.csv", "malware.exe", "script.bat"],
        },
        http_client=client,
    )
    assert res.ok is True
    assert res.data["file_count"] == 2
    assert len(res.outbound_media) == 2
    assert all(it.kind == "file" for it in res.outbound_media)
    assert [it.media_file for it in res.outbound_media] == ["game.html", "data.csv"]
    assert all(it.media_url.startswith("/wechat/agent/media/sfile_") for it in res.outbound_media)
    assert "malware.exe" in res.display_text and "script.bat" in res.display_text
    # Ensure files actually exist on disk under media_dir
    for it in res.outbound_media:
        stored = it.media_url.removeprefix("/wechat/agent/media/")
        assert (ctx.config.media_dir / stored).is_file()


def test_agent_loop_auto_mounts_skill_scoped_tool_on_followup_turn(tmp_path: Path) -> None:
    from wechat_agent.core.loop import AgentLoop
    from wechat_agent.types import LLMResponse, ToolCall

    ctx = _make_ctx(tmp_path, bay_url="")

    class _FollowupProvider:
        def __init__(self) -> None:
            self.n = 0

        def chat(
            self,
            *,
            instructions: str,
            messages: Any,
            tools: Any = (),
            timeout_s: float = 40.0,
            session_key: str = "",
        ) -> LLMResponse:
            self.n += 1
            if self.n == 1:
                return LLMResponse(
                    tool_calls=(
                        ToolCall(call_id="c1", name="run_code", arguments={"code": "print(1)"}),
                    ),
                    finish_reason="tool_calls",
                )
            return LLMResponse(content="done")

    loop = AgentLoop(provider=_FollowupProvider(), registry=ctx.registry, db=ctx.db, config=ctx.config)
    res = loop.run(
        scope=ctx.scope,
        actor=ctx.actor,
        memory=ctx.memory,
        instructions="你是助手",
        messages=[{"role": "user", "content": "再来一张"}],
        persisted_user_message={"role": "user", "content": "再来一张"},
        allow_tools=True,
        mounted_tools=frozenset(),  # Simulate a follow-up with no keyword trigger
    )
    # Tool MUST be authorized and executed (not rejected as '当前未激活'); it only fails because bay_url=""
    assert res.tool_calls_executed == 1
    assert res.tool_traces[0].authorized is True
    assert res.tool_traces[0].error == "sandbox_not_configured"
