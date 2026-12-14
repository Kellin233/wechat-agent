"""Unit tests for the Shipyard Neo `run_code` sandbox tool and `code_sandbox` skill."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from wechat_agent.config import AgentConfig
from wechat_agent.core.skills import match_triggered_skills
from wechat_agent.core.tools import ToolContext, ToolRegistry
from wechat_agent.memory.service import ScopedMemory
from wechat_agent.storage.db import Database
from wechat_agent.tools.all import register_all_tools
from wechat_agent.tools import sandbox as sandbox_mod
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


@pytest.mark.parametrize("download_mode", ["http_404", "empty_200"])
def test_missing_or_empty_output_image_marks_failure_without_success_claim(
    tmp_path: Path, download_mode: str
) -> None:
    _SANDBOX_POOL._entries.clear()

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/v1/sandboxes":
            return httpx.Response(201, json={"id": "sbx_missing"})
        if request.url.path == "/v1/sandboxes/sbx_missing/python/exec":
            return httpx.Response(
                200,
                json={"success": True, "output": "running drawing code\n", "exit_code": 0},
            )
        if request.url.path == "/v1/sandboxes/sbx_missing/filesystem/download":
            assert request.url.params.get("path") == "out.png"
            if download_mode == "http_404":
                return httpx.Response(404)
            return httpx.Response(200, content=b"")
        raise AssertionError(f"Unexpected: {request.method} {request.url}")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    ctx = _make_ctx(tmp_path, scope_id="group:synth-group-17")
    res = _h_run_code(
        ctx,
        {"language": "python", "code": "print('drawing')", "output_files": ["out.png"]},
        http_client=client,
    )

    assert res.ok is False
    assert res.error == "output_artifacts_missing"
    assert res.data["degraded"] is True
    assert res.data["missing_files"] == ["out.png"]
    assert res.data["image_count"] == 0
    assert res.outbound_media == ()
    assert "out.png" in res.display_text
    assert "未生成" in res.display_text
    assert "已生成" not in res.display_text
    assert "已发送" not in res.display_text
    assert "已画好" not in res.display_text
    assert "画好啦" not in res.display_text


def test_partial_missing_output_image_degrades_and_keeps_returned_media(tmp_path: Path) -> None:
    _SANDBOX_POOL._entries.clear()

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/v1/sandboxes":
            return httpx.Response(201, json={"id": "sbx_partial"})
        if request.url.path == "/v1/sandboxes/sbx_partial/python/exec":
            return httpx.Response(200, json={"success": True, "output": "ok\n", "exit_code": 0})
        if request.url.path == "/v1/sandboxes/sbx_partial/filesystem/download":
            p = request.url.params.get("path", "")
            if p == "ok.png":
                return httpx.Response(200, content=TINY_PNG)
            if p == "missing.png":
                return httpx.Response(404)
            raise AssertionError(f"unexpected download path {p}")
        raise AssertionError(f"Unexpected: {request.method} {request.url}")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    ctx = _make_ctx(tmp_path, scope_id="group:synth-group-17")
    res = _h_run_code(
        ctx,
        {"code": "print('ok')", "output_files": ["ok.png", "missing.png"]},
        http_client=client,
    )

    assert res.ok is False
    assert res.error == "output_artifacts_missing"
    assert res.data["degraded"] is True
    assert res.data["missing_files"] == ["missing.png"]
    assert res.data["image_count"] == 1
    assert len(res.outbound_media) == 1
    assert "missing.png" in res.display_text
    assert "已生成" not in res.display_text
    assert "已发送" not in res.display_text


def test_system_prompt_and_skill_require_real_media_artifact_for_generation_claims(
    tmp_path: Path,
) -> None:
    from wechat_agent.memory.context import ContextBuilder, load_persona_text
    from wechat_agent.memory.service import ScopedHistory
    from wechat_agent.types import InboundEvent

    db = Database(tmp_path / "prompt.db")
    scope = Scope("group", "group:synth-group-17", "synth-group-17", display_name="合成测试群")
    actor = Actor("user", "u_alice", "Alice", is_admin=False)
    builder = ContextBuilder(REPO_ROOT / "personas", skills_dir=REPO_ROOT / "skills")
    built = builder.build_context(
        scope=scope,
        actor=actor,
        event=InboundEvent(
            "e17", "synth-group-17", True, "u_alice", "Alice", "照着这张历史图片再画一张新图", True
        ),
        persona_name="klee",
        memory=ScopedMemory(db, scope),
        history=ScopedHistory(db, scope),
    )
    instructions = built.system_instructions
    assert len(instructions) <= 1500
    assert "媒体产物" in instructions
    assert "才能声称生成成功" in instructions
    assert "无法生成" in instructions
    assert "脚本绘图" in instructions
    assert "生成式图像" in instructions
    assert "照着历史图片重画" in instructions
    assert "普通图表" in instructions
    assert "直接按要求绘制" in instructions
    assert "run_code" not in instructions

    persona_body = load_persona_text(REPO_ROOT / "personas", "klee")
    assert "媒体生成纪律" not in persona_body
    assert "媒体产物" not in persona_body
    assert "脚本绘制" not in persona_body

    skill_body = (REPO_ROOT / "skills" / "code_sandbox.md").read_text(encoding="utf-8")
    assert "生成式图像" in skill_body
    assert "不等同于" in skill_body
    assert "媒体产物" in skill_body
    assert "不得宣称" in skill_body
    assert "普通图表" in skill_body
    assert "直接按要求绘制" in skill_body
    lines = skill_body.splitlines()
    assert any(line.startswith("6. 边界说明") for line in lines)
    assert "\\n6." not in skill_body
    db.close()


def test_all_invalid_output_paths_are_rejected_not_pseudo_success(tmp_path: Path) -> None:
    _SANDBOX_POOL._entries.clear()

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/v1/sandboxes":
            return httpx.Response(201, json={"id": "sbx_invalid_paths"})
        if request.url.path == "/v1/sandboxes/sbx_invalid_paths/python/exec":
            return httpx.Response(200, json={"success": True, "output": "ok\n", "exit_code": 0})
        if request.url.path.endswith("/filesystem/download"):
            raise AssertionError("invalid output paths must not be downloaded")
        raise AssertionError(f"Unexpected: {request.method} {request.url}")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    ctx = _make_ctx(tmp_path, scope_id="group:synth-group-17")
    res = _h_run_code(
        ctx,
        {
            "language": "python",
            "code": "print('ok')",
            "output_files": ["../etc/passwd.png", "/abs/out.png"],
        },
        http_client=client,
    )

    assert res.ok is False
    assert res.error == "output_artifacts_rejected"
    assert res.data["degraded"] is True
    assert len(res.data["rejected_files"]) == 2
    assert any("../etc/passwd.png" in item for item in res.data["rejected_files"])
    assert any("/abs/out.png" in item for item in res.data["rejected_files"])
    assert res.outbound_media == ()
    assert "../etc/passwd.png" in res.display_text
    assert "未生成" in res.display_text
    assert "已生成" not in res.display_text
    assert "已发送" not in res.display_text


def test_only_rejected_safe_suffix_output_files_are_not_success(tmp_path: Path) -> None:
    _SANDBOX_POOL._entries.clear()

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/v1/sandboxes":
            return httpx.Response(201, json={"id": "sbx_rejected_only"})
        if request.url.path == "/v1/sandboxes/sbx_rejected_only/python/exec":
            return httpx.Response(200, json={"success": True, "output": "ok\n", "exit_code": 0})
        if request.url.path.endswith("/filesystem/download"):
            raise AssertionError("rejected suffix files must not be downloaded")
        raise AssertionError(f"Unexpected: {request.method} {request.url}")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    ctx = _make_ctx(tmp_path, scope_id="group:synth-group-17")
    res = _h_run_code(
        ctx,
        {"code": "print('ok')", "output_files": ["malware.exe", "script.bat"]},
        http_client=client,
    )

    assert res.ok is False
    assert res.error == "output_artifacts_rejected"
    assert res.data["degraded"] is True
    assert res.data["rejected_files"] == ["malware.exe", "script.bat"]
    assert res.outbound_media == ()
    assert "malware.exe" in res.display_text and "script.bat" in res.display_text
    assert "未生成" in res.display_text
    assert "已生成" not in res.display_text
    assert "已发送" not in res.display_text


def test_python_success_with_empty_inline_images_is_degraded(tmp_path: Path) -> None:
    _SANDBOX_POOL._entries.clear()

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/v1/sandboxes":
            return httpx.Response(201, json={"id": "sbx_empty_inline"})
        if request.url.path == "/v1/sandboxes/sbx_empty_inline/python/exec":
            return httpx.Response(
                200,
                json={
                    "success": True,
                    "output": "plot done\n",
                    "exit_code": 0,
                    "data": {"output": {"text": "plot done\n", "images": []}},
                },
            )
        raise AssertionError(f"Unexpected: {request.method} {request.url}")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    ctx = _make_ctx(tmp_path, scope_id="group:synth-group-17")
    res = _h_run_code(
        ctx,
        {
            "language": "python",
            "code": "import matplotlib.pyplot as plt\nplt.plot([1, 2, 3])\nplt.show()",
        },
        http_client=client,
    )

    assert res.ok is False
    assert res.error == "output_artifacts_missing"
    assert res.data["degraded"] is True
    assert res.data["inline_image_missing"] is True
    assert res.data["image_count"] == 0
    assert res.outbound_media == ()
    assert "未生成" in res.display_text
    assert "无法生成" in res.display_text
    assert "已生成" not in res.display_text
    assert "已发送" not in res.display_text


def _fake_clock_ctx(tmp_path: Path, deadline: float) -> ToolContext:
    ctx = _make_ctx(tmp_path, scope_id="group:synth-group-19")
    ctx.deadline_monotonic = deadline
    return ctx


def test_sandbox_deadline_bounds_downloads_and_preserves_partial_media(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _SANDBOX_POOL._entries.clear()
    clock = {"now": 1000.0}
    monkeypatch.setattr(sandbox_mod, "_now", lambda: clock["now"], raising=False)
    exec_timeouts: list[float] = []
    download_timeouts: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/v1/sandboxes":
            return httpx.Response(201, json={"id": "sbx_budget"})
        if request.url.path == "/v1/sandboxes/sbx_budget/python/exec":
            exec_timeouts.append(request.extensions["timeout"]["read"])
            return httpx.Response(200, json={"success": True, "output": "ok\n", "exit_code": 0})
        if request.url.path.endswith("/filesystem/download"):
            rel = request.url.params["path"]
            dl_timeout = request.extensions["timeout"]["read"]
            download_timeouts.append(dl_timeout)
            if rel == "img3.png":
                clock["now"] += dl_timeout
                raise httpx.ReadTimeout("synthetic download timeout", request=request)
            clock["now"] += 1.0
            return httpx.Response(200, content=TINY_PNG)
        raise AssertionError(f"Unexpected: {request.method} {request.url}")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    ctx = _fake_clock_ctx(tmp_path, deadline=1004.0)
    res = _h_run_code(
        ctx,
        {
            "code": "print('ok')",
            "output_files": ["img1.png", "img2.png", "img3.png", "img4.png"],
        },
        http_client=client,
    )

    assert res.ok is False
    assert res.error == "sandbox_timeout"
    assert len(res.outbound_media) == 2
    assert res.data["sent_count"] == 2
    assert res.data["requested_count"] == 4
    assert res.data["missing_files"] == ["img3.png"]
    assert res.data["not_attempted_files"] == ["img4.png"]
    assert res.data["partial"] is True
    assert res.data["degraded"] is True
    assert res.data["timed_out"] is True
    assert "已发出 2 张" in res.display_text
    assert "另有 2 张未取回/尚未尝试" in res.display_text
    assert "请重发" not in res.display_text and "再发一次" not in res.display_text
    assert download_timeouts == pytest.approx([2.5, 1.5, 0.5], abs=1e-6)
    assert exec_timeouts and exec_timeouts[0] <= 2.5 + 1e-6
    assert clock["now"] <= 1004.0 - 1.5 + 1e-6
    assert ctx.config.media_dir.is_dir()


def test_sandbox_exec_timeout_returns_structured_progress(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _SANDBOX_POOL._entries.clear()
    clock = {"now": 1000.0}
    monkeypatch.setattr(sandbox_mod, "_now", lambda: clock["now"], raising=False)
    seen: list[tuple[float, dict[str, Any]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/v1/sandboxes":
            return httpx.Response(201, json={"id": "sbx_exec_timeout"})
        if request.url.path.endswith("/python/exec"):
            seen.append(
                (
                    request.extensions["timeout"]["read"],
                    json.loads(request.content.decode("utf-8")),
                )
            )
            raise httpx.ReadTimeout("synthetic exec timeout", request=request)
        raise AssertionError(f"Unexpected: {request.method} {request.url}")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    ctx = _fake_clock_ctx(tmp_path, deadline=1004.0)
    res = _h_run_code(
        ctx,
        {
            "code": "print('slow')",
            "timeout_s": 15,
            "output_files": ["a.png", "b.png", "c.png", "d.png"],
        },
        http_client=client,
    )

    assert res.ok is False
    assert res.error == "sandbox_timeout"
    assert res.outbound_media == ()
    assert res.data["sent_count"] == 0
    assert res.data["requested_count"] == 4
    assert res.data["not_attempted_files"] == ["a.png", "b.png", "c.png", "d.png"]
    assert res.data["degraded"] is True
    assert res.data["timed_out"] is True
    assert "已发出 0 张" in res.display_text
    assert "另有 4 张未取回/尚未尝试" in res.display_text
    assert "请重发" not in res.display_text and "再发一次" not in res.display_text
    assert seen and seen[0][0] <= 2.5 + 1e-6
    assert seen[0][1]["timeout"] <= 2.5


def test_sandbox_over_image_limit_returns_remaining_batch_list(tmp_path: Path) -> None:
    _SANDBOX_POOL._entries.clear()
    downloaded: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/v1/sandboxes":
            return httpx.Response(201, json={"id": "sbx_batch"})
        if request.url.path == "/v1/sandboxes/sbx_batch/python/exec":
            return httpx.Response(200, json={"success": True, "output": "ok\n", "exit_code": 0})
        if request.url.path.endswith("/filesystem/download"):
            downloaded.append(request.url.params["path"])
            return httpx.Response(200, content=TINY_PNG)
        raise AssertionError(f"Unexpected: {request.method} {request.url}")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    ctx = _make_ctx(tmp_path, scope_id="group:synth-group-19")
    files = [f"img{i}.png" for i in range(1, 12)]
    res = _h_run_code(
        ctx,
        {"code": "print('ok')", "output_files": files},
        http_client=client,
    )

    assert len(res.outbound_media) == 9
    assert downloaded == files[:9]
    assert res.ok is False
    assert res.data["sent_count"] == 9
    assert res.data["requested_count"] == 11
    assert res.data["not_attempted_files"] == ["img10.png", "img11.png"]
    assert res.data["partial"] is True
    assert res.data["degraded"] is True
    assert "已发出 9 张" in res.display_text
    assert "单次最多" in res.display_text
    assert "img10.png" in res.display_text and "img11.png" in res.display_text
    assert "全部" not in res.display_text


def test_code_sandbox_skill_documents_batch_limit() -> None:
    body = (REPO_ROOT / "skills" / "code_sandbox.md").read_text(encoding="utf-8")
    assert "单次最多回传 9 张图片" in body
    assert "合并转发聊天记录" in body
    assert "分" in body and "剩余" in body and "不得宣称全部完成" in body


def test_sandbox_timeout_without_output_files_keeps_actionable_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _SANDBOX_POOL._entries.clear()
    clock = {"now": 1000.0}
    monkeypatch.setattr(sandbox_mod, "_now", lambda: clock["now"], raising=False)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/v1/sandboxes":
            return httpx.Response(201, json={"id": "sbx_plain_timeout"})
        if request.url.path.endswith("/python/exec"):
            raise httpx.ReadTimeout("synthetic plain timeout", request=request)
        raise AssertionError(f"Unexpected: {request.method} {request.url}")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    ctx = _fake_clock_ctx(tmp_path, deadline=1004.0)
    res = _h_run_code(
        ctx,
        {"code": "print('slow')", "timeout_s": 15},
        http_client=client,
    )

    assert res.ok is False
    assert res.error == "sandbox_timeout"
    assert "沙箱执行超时" in res.display_text
    assert "请简化代码或减少循环次数" in res.display_text
    assert "已发出 0 个" not in res.display_text
    assert "未取回/尚未尝试" not in res.display_text
    assert res.data["sent_count"] == 0 and res.data["requested_count"] == 0
    assert res.data["timed_out"] is True and res.data["degraded"] is True


def test_sandbox_mixed_inline_and_output_counts_use_consistent_denominator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _SANDBOX_POOL._entries.clear()
    clock = {"now": 1000.0}
    monkeypatch.setattr(sandbox_mod, "_now", lambda: clock["now"], raising=False)
    png_b64 = base64.b64encode(TINY_PNG).decode("ascii")

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/v1/sandboxes":
            return httpx.Response(201, json={"id": "sbx_mixed"})
        if request.url.path == "/v1/sandboxes/sbx_mixed/python/exec":
            return httpx.Response(
                200,
                json={
                    "success": True,
                    "output": "ok\n",
                    "exit_code": 0,
                    "data": {"output": {"images": [{"image/png": png_b64}, {"image/png": png_b64}]}},
                },
            )
        if request.url.path.endswith("/filesystem/download"):
            rel = request.url.params["path"]
            dl_timeout = request.extensions["timeout"]["read"]
            if rel == "out1.png":
                clock["now"] += 1.5
                return httpx.Response(200, content=TINY_PNG)
            if rel == "out2.png":
                clock["now"] += dl_timeout
                raise httpx.ReadTimeout("synthetic mixed timeout", request=request)
        raise AssertionError(f"Unexpected: {request.method} {request.url}")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    ctx = _fake_clock_ctx(tmp_path, deadline=1004.0)
    res = _h_run_code(
        ctx,
        {"code": "print('ok')", "output_files": ["out1.png", "out2.png"]},
        http_client=client,
    )

    assert len(res.outbound_media) == 3
    assert res.data["sent_count"] == 3
    assert res.data["requested_count"] == 4
    assert res.data["sent_count"] <= res.data["requested_count"]
    assert "已发出 3 张" in res.display_text
    assert "另有 1 张未取回/尚未尝试" in res.display_text
    assert "共请求 4 张" in res.display_text
    assert "共请求 2 张" not in res.display_text
