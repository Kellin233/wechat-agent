"""Isolated code execution tool backed by Shipyard Neo Bay API v1.

Design & Security Invariants:
- Skill-scoped (`skill_scoped=True`, mounted via `skills/code_sandbox.md`) so the 8
  always-on core LLM verbs stay untouched on normal chat turns.
- Strict per-scope isolation: each `scope_id` owns its own Shipyard Sandbox instance;
  sandboxes are never shared across groups or DMs.
- Scope-locked media input: optional `input_media_id` is resolved strictly inside
  `ctx.scope.scope_id` before uploading to `/workspace/input.<ext>`.
- Automatic image delivery: Base64 PNG outputs from IPython (`plt.show()`) and optional
  `output_files` under `/workspace` are saved into `ctx.config.media_dir` and attached as
  `OutboundItem(kind="image")` for direct WeChat delivery.
- Never leaks internal endpoint URLs or bearer tokens in user/LLM-facing errors.
"""

from __future__ import annotations

import base64
import posixpath
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import httpx

from wechat_agent.core.preprocess import resolve_safe_media_path
from wechat_agent.core.tools import ToolContext, ToolRegistry, ToolSpec
from wechat_agent.types import OutboundItem, ToolResult

MAX_OUTPUT_CHARS = 3500
MAX_IMAGES = 4
MAX_FILES = 3
MAX_VIDEOS = 1
MAX_IMAGE_BYTES = 8 * 1024 * 1024
MAX_FILE_BYTES = 15 * 1024 * 1024
MAX_VIDEO_BYTES = 50 * 1024 * 1024
ALLOWED_IMAGE_EXTS = frozenset({".png", ".jpg", ".jpeg", ".gif", ".webp"})
ALLOWED_VIDEO_EXTS = frozenset({".mp4"})
# Safe non-executable attachment extensions allowed to be sent as WeChat files.
# Explicitly excludes Windows/OS executables (.exe/.bat/.cmd/.ps1/.vbs/.msi/.dll/.scr/.com/.sh/.lnk).
ALLOWED_FILE_EXTS = frozenset({
    ".html", ".htm", ".txt", ".md", ".csv", ".tsv", ".json", ".yaml", ".yml",
    ".xml", ".py", ".js", ".ts", ".css", ".svg", ".sql", ".log", ".ini",
    ".pdf", ".docx", ".xlsx", ".pptx", ".zip", ".tar", ".gz",
})

# Python code that clearly expects an inline image artifact (plt.show()/savefig/PIL/cv2/turtle).
_PY_IMAGE_CODE_RE = re.compile(
    r"(?:matplotlib|pyplot|\bplt\s*\.|savefig\s*\(|\bPIL\b|Pillow|ImageDraw|Image\.open|"
    r"imshow\s*\(|cv2\s*\.(?:imwrite|imshow)|turtle\b)"
)

# Bound the whole sandbox call (exec + artifact downloads) inside the turn budget.
SANDBOX_LOOP_HEADROOM_S = 1.5
SANDBOX_DOWNLOAD_TIMEOUT_S = 15.0
SANDBOX_OUTPUT_BUDGET_S = 15.0
SANDBOX_HTTP_GRACE_S = 5.0
SANDBOX_MIN_OP_S = 0.1


def _now() -> float:
    return time.monotonic()


def _deadline_left(deadline: float) -> float:
    return deadline - _now()


def _exec_budget(deadline: float, configured_timeout_s: int) -> tuple[int, float] | None:
    remaining = _deadline_left(deadline)
    if remaining <= SANDBOX_MIN_OP_S:
        return None
    body_timeout = max(1, min(configured_timeout_s, int(remaining)))
    http_timeout = max(0.1, min(float(body_timeout) + SANDBOX_HTTP_GRACE_S, remaining))
    return body_timeout, http_timeout


def _format_media_progress(
    outbound_media: list[OutboundItem],
    output_files: list[str],
    missing_files: list[str],
    not_attempted_files: list[str],
    *,
    stage: str = "",
    requested_total: int | None = None,
) -> tuple[str, int, int, list[str], bool]:
    sent_count = len(outbound_media)
    requested_count = (
        requested_total
        if requested_total is not None
        else len(output_files)
        if output_files
        else sent_count + len(missing_files) + len(not_attempted_files)
    )
    remaining = list(dict.fromkeys([*missing_files, *not_attempted_files]))
    all_requested_images = bool(output_files) and all(
        Path(_validate_rel_workspace_path(p) or str(p)).suffix.lower() in ALLOWED_IMAGE_EXTS
        for p in output_files
    )
    images_only = all_requested_images or (
        not output_files
        and bool(outbound_media)
        and all(it.kind == "image" for it in outbound_media)
    )
    unit = "张" if images_only else "个"
    prefix = f"沙箱在{stage}阶段超出本轮时间预算：" if stage else ""
    if remaining:
        msg = (
            f"{prefix}已发出 {sent_count} {unit}，另有 {len(remaining)} {unit}未取回/尚未尝试："
            f"{'、'.join(remaining)}（共请求 {requested_count} {unit}）。"
        )
    else:
        msg = (
            f"{prefix}已发出 {sent_count} {unit}，另有 "
            f"{max(0, requested_count - sent_count)} {unit}未取回/尚未尝试"
            f"（共请求 {requested_count} {unit}）。"
        )
    partial = bool(sent_count > 0 and (remaining or requested_count > sent_count))
    return msg, sent_count, requested_count, remaining, partial


def _truncate(text: str, limit: int = MAX_OUTPUT_CHARS) -> str:
    raw = text.strip()
    if len(raw) <= limit:
        return raw
    return raw[:limit] + f"\n...(输出已截断，共 {len(raw)} 字)"


def _validate_rel_workspace_path(path: str) -> str | None:
    """Return a clean relative path under /workspace, or None if invalid/escaping."""
    raw = str(path or "").strip().replace("\\", "/")
    if not raw or "\x00" in raw or raw.startswith("/"):
        return None
    norm = posixpath.normpath(raw)
    if norm in (".", "..") or norm.startswith("../") or norm.startswith("/"):
        return None
    return norm


class _ScopeSandboxPool:
    """In-memory per-scope Shipyard Sandbox cache (thread-safe, strictly scope-locked)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        # scope_id -> (sandbox_id, expires_at_monotonic)
        self._entries: dict[str, tuple[str, float]] = {}

    def get(self, scope_id: str) -> str | None:
        now = time.monotonic()
        with self._lock:
            entry = self._entries.get(scope_id)
            if entry is None:
                return None
            sbx_id, exp = entry
            if now >= exp:
                self._entries.pop(scope_id, None)
                return None
            return sbx_id

    def set(self, scope_id: str, sandbox_id: str, ttl_s: int) -> None:
        # Leave a 30s safety margin before Bay's actual TTL expiry
        exp = time.monotonic() + max(30, ttl_s - 30)
        with self._lock:
            self._entries[scope_id] = (sandbox_id, exp)

    def clear(self, scope_id: str) -> str | None:
        with self._lock:
            entry = self._entries.pop(scope_id, None)
            return entry[0] if entry else None


_SANDBOX_POOL = _ScopeSandboxPool()


def _bay_headers(token: str) -> dict[str, str]:
    headers = {"Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _create_sandbox(
    client: httpx.Client,
    *,
    base_url: str,
    token: str,
    profile: str,
    ttl_s: int,
    timeout_s: float = 30.0,
) -> str:
    resp = client.post(
        f"{base_url}/v1/sandboxes",
        headers=_bay_headers(token),
        json={"profile": profile, "ttl": ttl_s},
        timeout=max(0.1, float(timeout_s)),
    )
    resp.raise_for_status()
    payload = resp.json()
    sbx_id = str(payload.get("id") or "").strip()
    if not sbx_id:
        raise RuntimeError("Bay returned empty sandbox id")
    return sbx_id


def _delete_sandbox_best_effort(
    client: httpx.Client,
    *,
    base_url: str,
    token: str,
    sandbox_id: str,
    timeout_s: float = 10.0,
) -> None:
    try:
        client.delete(
            f"{base_url}/v1/sandboxes/{sandbox_id}",
            headers=_bay_headers(token),
            timeout=max(0.1, float(timeout_s)),
        )
    except Exception:
        pass


def _resolve_scope_media(ctx: ToolContext, media_id: str) -> Path | None:
    """Resolve a stored media file strictly within `ctx.scope.scope_id`."""
    if ctx.config is None or ctx.db is None or not media_id:
        return None
    with ctx.db.read() as conn:
        row = conn.execute(
            """
            SELECT media_path FROM normalized_messages
            WHERE scope_id = ? AND media_id = ?
            ORDER BY id DESC LIMIT 1
            """,
            (ctx.scope.scope_id, media_id),
        ).fetchone()
    if not row or not row["media_path"]:
        return None
    return resolve_safe_media_path(ctx.config.media_dir, str(row["media_path"]))


def _upload_input_media(
    client: httpx.Client,
    *,
    base_url: str,
    token: str,
    sandbox_id: str,
    local_path: Path,
    timeout_s: float = 20.0,
) -> str:
    ext = local_path.suffix.lower()
    if ext not in ALLOWED_IMAGE_EXTS:
        ext = ".png"
    target_rel = f"input{ext}"
    with local_path.open("rb") as fh:
        resp = client.post(
            f"{base_url}/v1/sandboxes/{sandbox_id}/filesystem/upload",
            headers=_bay_headers(token),
            data={"path": target_rel},
            files={"file": (target_rel, fh, "application/octet-stream")},
            timeout=max(0.1, float(timeout_s)),
        )
    resp.raise_for_status()
    return f"/workspace/{target_rel}"


def _save_image_bytes(media_dir: Path, raw: bytes, ext: str = ".png") -> OutboundItem | None:
    if not raw or len(raw) > MAX_IMAGE_BYTES:
        return None
    clean_ext = ext.lower() if ext.lower() in ALLOWED_IMAGE_EXTS else ".png"
    media_dir.mkdir(parents=True, exist_ok=True)
    fname = f"sandbox_{uuid.uuid4().hex[:12]}{clean_ext}"
    out_path = media_dir / fname
    out_path.write_bytes(raw)
    return OutboundItem(
        kind="image",
        media_url=f"/wechat/agent/media/{fname}",
        media_file=fname,
    )


def _sanitize_display_filename(name: str, ext: str) -> str:
    stem = Path(name).stem
    clean_stem = re.sub(r"[^a-zA-Z0-9._\-\u4e00-\u9fff]+", "_", stem).strip("._-")
    if not clean_stem:
        clean_stem = "attachment"
    return f"{clean_stem[:60]}{ext.lower()}"


def _save_file_bytes(media_dir: Path, raw: bytes, original_name: str) -> OutboundItem | None:
    if not raw or len(raw) > MAX_FILE_BYTES:
        return None
    ext = Path(original_name).suffix.lower()
    if ext not in ALLOWED_FILE_EXTS:
        return None
    display_name = _sanitize_display_filename(original_name, ext)
    # Keep disk/URL filename strictly ASCII-safe & unique while preserving human display_name in media_file
    ascii_stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", Path(display_name).stem).strip("_") or "file"
    stored_name = f"sfile_{uuid.uuid4().hex[:10]}_{ascii_stem[:28]}{ext}"
    media_dir.mkdir(parents=True, exist_ok=True)
    out_path = media_dir / stored_name
    out_path.write_bytes(raw)
    return OutboundItem(
        kind="file",
        media_url=f"/wechat/agent/media/{stored_name}",
        media_file=display_name,
    )


def _extract_ipython_images(
    payload: dict[str, Any],
    media_dir: Path,
    overflow_names: list[str] | None = None,
) -> list[OutboundItem]:
    items: list[OutboundItem] = []
    data = payload.get("data")
    if not isinstance(data, dict):
        return items
    output = data.get("output")
    raw_images: Any = None
    if isinstance(output, dict):
        raw_images = output.get("images")
    elif isinstance(data.get("images"), list):
        raw_images = data.get("images")
    if not isinstance(raw_images, list):
        return items

    for idx, entry in enumerate(raw_images):
        if len(items) >= MAX_IMAGES:
            if overflow_names is not None:
                overflow_names.extend(
                    f"inline_image_{j + 1}.png" for j in range(idx, len(raw_images))
                )
            break
        b64_str = ""
        ext = ".png"
        if isinstance(entry, str):
            b64_str = entry
        elif isinstance(entry, dict):
            for mime, candidate_ext in (
                ("image/png", ".png"),
                ("image/jpeg", ".jpg"),
                ("image/gif", ".gif"),
                ("image/webp", ".webp"),
            ):
                if isinstance(entry.get(mime), str) and entry[mime].strip():
                    b64_str = entry[mime].strip()
                    ext = candidate_ext
                    break
            if not b64_str and isinstance(entry.get("data"), str):
                b64_str = entry["data"].strip()
        if not b64_str:
            continue
        if "," in b64_str and b64_str.startswith("data:"):
            b64_str = b64_str.split(",", 1)[1]
        try:
            raw = base64.b64decode(b64_str, validate=False)
        except Exception:
            continue
        item = _save_image_bytes(media_dir, raw, ext=ext)
        if item is not None:
            items.append(item)
    return items


def _save_video_bytes(media_dir: Path, raw: bytes, original_name: str) -> OutboundItem | None:
    if not raw or len(raw) > MAX_VIDEO_BYTES:
        return None
    ext = Path(original_name).suffix.lower()
    if ext not in ALLOWED_VIDEO_EXTS:
        return None
    display_name = _sanitize_display_filename(original_name, ext)
    ascii_stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", Path(display_name).stem).strip("_") or "video"
    stored_name = f"svid_{uuid.uuid4().hex[:10]}_{ascii_stem[:24]}{ext}"
    media_dir.mkdir(parents=True, exist_ok=True)
    out_path = media_dir / stored_name
    out_path.write_bytes(raw)
    return OutboundItem(
        kind="video",
        media_url=f"/wechat/agent/media/{stored_name}",
        media_file=display_name,
    )


def _download_output_artifacts(
    client: httpx.Client,
    *,
    base_url: str,
    token: str,
    sandbox_id: str,
    output_files: list[str],
    media_dir: Path,
    existing_image_count: int,
    deadline_monotonic: float | None = None,
) -> tuple[list[OutboundItem], list[str], list[str], list[str], bool]:
    items: list[OutboundItem] = []
    rejected: list[str] = []
    missing: list[str] = []
    not_attempted: list[str] = []
    timed_out = False
    img_count = existing_image_count
    file_count = 0
    video_count = 0
    for idx, raw_path in enumerate(output_files):
        rel = _validate_rel_workspace_path(raw_path)
        if not rel:
            rejected.append(str(raw_path).strip())
            continue
        ext = Path(rel).suffix.lower()
        is_img = ext in ALLOWED_IMAGE_EXTS
        is_vid = ext in ALLOWED_VIDEO_EXTS
        is_file = ext in ALLOWED_FILE_EXTS
        if not is_img and not is_vid and not is_file:
            rejected.append(Path(rel).name)
            continue
        if is_img and img_count >= MAX_IMAGES:
            not_attempted.append(rel)
            continue
        if is_vid and video_count >= MAX_VIDEOS:
            not_attempted.append(rel)
            continue
        if is_file and file_count >= MAX_FILES:
            not_attempted.append(rel)
            continue
        if deadline_monotonic is not None:
            remaining = _deadline_left(deadline_monotonic)
            if remaining <= SANDBOX_MIN_OP_S:
                timed_out = True
                for rest in output_files[idx:]:
                    rest_rel = _validate_rel_workspace_path(rest)
                    not_attempted.append(rest_rel or str(rest).strip())
                break
            dl_timeout = max(0.1, min(SANDBOX_DOWNLOAD_TIMEOUT_S, remaining))
        else:
            dl_timeout = SANDBOX_DOWNLOAD_TIMEOUT_S
        try:
            resp = client.get(
                f"{base_url}/v1/sandboxes/{sandbox_id}/filesystem/download",
                headers=_bay_headers(token),
                params={"path": rel},
                timeout=dl_timeout,
            )
            if resp.status_code != 200:
                missing.append(rel)
                continue
            item: OutboundItem | None = None
            if is_img:
                item = _save_image_bytes(media_dir, resp.content, ext=ext)
                if item is not None:
                    img_count += 1
            elif is_vid:
                item = _save_video_bytes(media_dir, resp.content, original_name=Path(rel).name)
                if item is not None:
                    video_count += 1
            else:
                item = _save_file_bytes(media_dir, resp.content, original_name=Path(rel).name)
                if item is not None:
                    file_count += 1
            if item is None:
                missing.append(rel)
            else:
                items.append(item)
        except httpx.TimeoutException:
            missing.append(rel)
            timed_out = True
            for rest in output_files[idx + 1:]:
                rest_rel = _validate_rel_workspace_path(rest)
                not_attempted.append(rest_rel or str(rest).strip())
            break
        except Exception:
            missing.append(rel)
            continue
    return items, rejected, missing, not_attempted, timed_out


def _exec_once(
    client: httpx.Client,
    *,
    base_url: str,
    token: str,
    sandbox_id: str,
    language: str,
    code: str,
    timeout_s: int,
    http_timeout_s: float | None = None,
) -> httpx.Response:
    headers = _bay_headers(token)
    http_timeout = (
        max(0.1, float(http_timeout_s))
        if http_timeout_s is not None
        else float(timeout_s) + SANDBOX_HTTP_GRACE_S
    )

    if language == "python":
        return client.post(
            f"{base_url}/v1/sandboxes/{sandbox_id}/python/exec",
            headers=headers,
            json={"code": code, "timeout": timeout_s},
            timeout=http_timeout,
        )

    if language == "javascript":
        script_name = f"_run_{uuid.uuid4().hex[:8]}.mjs"
        write_resp = client.put(
            f"{base_url}/v1/sandboxes/{sandbox_id}/filesystem/files",
            headers=headers,
            json={"path": script_name, "content": code},
            timeout=max(0.1, min(15.0, http_timeout)),
        )
        if write_resp.status_code in (404, 409):
            return write_resp
        write_resp.raise_for_status()
        return client.post(
            f"{base_url}/v1/sandboxes/{sandbox_id}/shell/exec",
            headers=headers,
            json={"command": f"node {script_name}", "timeout": timeout_s},
            timeout=http_timeout,
        )

    # shell
    return client.post(
        f"{base_url}/v1/sandboxes/{sandbox_id}/shell/exec",
        headers=headers,
        json={"command": code, "timeout": timeout_s},
        timeout=http_timeout,
    )


def _h_run_code(
    ctx: ToolContext,
    args: dict[str, Any],
    *,
    http_client: httpx.Client | None = None,
) -> ToolResult:
    cfg = ctx.config
    if cfg is None or not cfg.sandbox_bay_url:
        return ToolResult(
            ok=False,
            display_text="代码沙箱尚未配置或未开启，暂时不能运行程序。",
            error="sandbox_not_configured",
        )

    code = str(args.get("code") or "").strip()
    if not code:
        return ToolResult(
            ok=False,
            display_text="缺少要执行的代码内容（code）。",
            error="missing_code",
        )

    language = str(args.get("language") or "python").strip().lower()
    if language in ("py", "python3"):
        language = "python"
    elif language in ("js", "node", "nodejs"):
        language = "javascript"
    elif language in ("sh", "bash"):
        language = "shell"
    if language not in ("python", "javascript", "shell"):
        return ToolResult(
            ok=False,
            display_text=f"暂不支持语言 `{language}`，支持 python / javascript / shell。",
            error="unsupported_language",
        )

    max_timeout = max(1, min(60, int(cfg.sandbox_timeout_s)))
    raw_timeout = args.get("timeout_s")
    try:
        timeout_s = max(1, min(max_timeout, int(raw_timeout))) if raw_timeout is not None else max_timeout
    except (TypeError, ValueError):
        timeout_s = max_timeout

    reset = bool(args.get("reset", False))
    input_media_id = str(args.get("input_media_id") or "").strip()
    raw_out_files = args.get("output_files")
    output_files = (
        [str(x).strip() for x in raw_out_files if str(x).strip()]
        if isinstance(raw_out_files, list)
        else []
    )

    local_input_path: Path | None = None
    if input_media_id:
        local_input_path = _resolve_scope_media(ctx, input_media_id)
        if local_input_path is None:
            return ToolResult(
                ok=False,
                display_text=f"当前会话中未找到图片 `{input_media_id}`，无法传入沙箱。",
                error="media_not_found_in_scope",
            )

    base_url = cfg.sandbox_bay_url.rstrip("/")
    token = cfg.sandbox_bay_token
    profile = cfg.sandbox_profile
    ttl_s = max(60, int(cfg.sandbox_ttl_s))
    scope_id = ctx.scope.scope_id

    call_start = _now()
    turn_deadline = float(getattr(ctx, "deadline_monotonic", 0.0) or 0.0)
    own_deadline = call_start + float(max_timeout) + SANDBOX_OUTPUT_BUDGET_S
    overall_deadline = (
        min(own_deadline, turn_deadline - SANDBOX_LOOP_HEADROOM_S)
        if turn_deadline > 0
        else own_deadline
    )

    outbound_media: list[OutboundItem] = []
    rejected_files: list[str] = []
    missing_files: list[str] = []
    not_attempted_files: list[str] = []
    output_items: list[OutboundItem] = []
    timed_out = False

    def _timeout_result(stage: str) -> ToolResult:
        if output_files and not outbound_media and not missing_files and not not_attempted_files:
            not_attempted_files.extend(output_files)
        if not output_files and not outbound_media and not missing_files and not not_attempted_files:
            msg = f"沙箱执行超时（超过 {timeout_s} 秒），请简化代码或减少循环次数。"
            return ToolResult(
                ok=False,
                data={
                    "language": language,
                    "success": False,
                    "degraded": True,
                    "partial": False,
                    "timed_out": True,
                    "timeout_stage": stage,
                    "missing_files": [],
                    "not_attempted_files": [],
                    "remaining_files": [],
                    "rejected_files": rejected_files,
                    "requested_output_files": [],
                    "requested_count": 0,
                    "sent_count": 0,
                    "image_count": 0,
                    "file_count": 0,
                },
                display_text=msg,
                llm_summary=msg,
                error="sandbox_timeout",
                outbound_media=(),
            )
        requested_total = len(output_files) + len(outbound_media)
        msg, sent_count, requested_count, remaining, partial = _format_media_progress(
            outbound_media,
            output_files,
            missing_files,
            not_attempted_files,
            stage=stage,
            requested_total=requested_total,
        )
        return ToolResult(
            ok=False,
            data={
                "language": language,
                "success": False,
                "degraded": True,
                "partial": partial,
                "timed_out": True,
                "timeout_stage": stage,
                "missing_files": missing_files,
                "not_attempted_files": not_attempted_files,
                "remaining_files": remaining,
                "rejected_files": rejected_files,
                "requested_output_files": output_files,
                "requested_count": requested_count,
                "sent_count": sent_count,
                "image_count": sum(1 for it in outbound_media if it.kind == "image"),
                "file_count": sum(1 for it in outbound_media if it.kind == "file"),
            },
            display_text=msg,
            llm_summary=msg,
            error="sandbox_timeout",
            outbound_media=tuple(outbound_media),
        )

    if _deadline_left(overall_deadline) <= SANDBOX_MIN_OP_S:
        return _timeout_result("执行")

    own_client = http_client is None
    client = http_client or httpx.Client()
    try:
        if reset:
            old_id = _SANDBOX_POOL.clear(scope_id)
            if old_id:
                _delete_sandbox_best_effort(
                    client,
                    base_url=base_url,
                    token=token,
                    sandbox_id=old_id,
                    timeout_s=min(10.0, max(0.1, _deadline_left(overall_deadline))),
                )

        sandbox_id = _SANDBOX_POOL.get(scope_id)
        if not sandbox_id:
            sandbox_id = _create_sandbox(
                client,
                base_url=base_url,
                token=token,
                profile=profile,
                ttl_s=ttl_s,
                timeout_s=min(30.0, max(0.1, _deadline_left(overall_deadline))),
            )
            _SANDBOX_POOL.set(scope_id, sandbox_id, ttl_s)

        uploaded_ws_path = ""
        if local_input_path is not None:
            try:
                uploaded_ws_path = _upload_input_media(
                    client,
                    base_url=base_url,
                    token=token,
                    sandbox_id=sandbox_id,
                    local_path=local_input_path,
                    timeout_s=min(20.0, max(0.1, _deadline_left(overall_deadline))),
                )
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code in (404, 409):
                    _SANDBOX_POOL.clear(scope_id)
                    if _deadline_left(overall_deadline) <= SANDBOX_MIN_OP_S:
                        return _timeout_result("上传")
                    sandbox_id = _create_sandbox(
                        client,
                        base_url=base_url,
                        token=token,
                        profile=profile,
                        ttl_s=ttl_s,
                        timeout_s=min(30.0, max(0.1, _deadline_left(overall_deadline))),
                    )
                    _SANDBOX_POOL.set(scope_id, sandbox_id, ttl_s)
                    uploaded_ws_path = _upload_input_media(
                        client,
                        base_url=base_url,
                        token=token,
                        sandbox_id=sandbox_id,
                        local_path=local_input_path,
                        timeout_s=min(20.0, max(0.1, _deadline_left(overall_deadline))),
                    )
                else:
                    raise

        exec_pair = _exec_budget(overall_deadline, timeout_s)
        if exec_pair is None:
            return _timeout_result("执行")
        exec_timeout_s, exec_http_timeout = exec_pair
        resp = _exec_once(
            client,
            base_url=base_url,
            token=token,
            sandbox_id=sandbox_id,
            language=language,
            code=code,
            timeout_s=exec_timeout_s,
            http_timeout_s=exec_http_timeout,
        )
        # Transparently recreate once if the cached sandbox expired or was GC'd
        if resp.status_code in (404, 409):
            _SANDBOX_POOL.clear(scope_id)
            if _deadline_left(overall_deadline) <= SANDBOX_MIN_OP_S:
                return _timeout_result("执行")
            sandbox_id = _create_sandbox(
                client,
                base_url=base_url,
                token=token,
                profile=profile,
                ttl_s=ttl_s,
                timeout_s=min(30.0, max(0.1, _deadline_left(overall_deadline))),
            )
            _SANDBOX_POOL.set(scope_id, sandbox_id, ttl_s)
            if local_input_path is not None:
                uploaded_ws_path = _upload_input_media(
                    client,
                    base_url=base_url,
                    token=token,
                    sandbox_id=sandbox_id,
                    local_path=local_input_path,
                    timeout_s=min(20.0, max(0.1, _deadline_left(overall_deadline))),
                )
            exec_pair = _exec_budget(overall_deadline, timeout_s)
            if exec_pair is None:
                return _timeout_result("执行")
            exec_timeout_s, exec_http_timeout = exec_pair
            resp = _exec_once(
                client,
                base_url=base_url,
                token=token,
                sandbox_id=sandbox_id,
                language=language,
                code=code,
                timeout_s=exec_timeout_s,
                http_timeout_s=exec_http_timeout,
            )

        resp.raise_for_status()
        payload = resp.json()

        success = bool(payload.get("success", False))
        raw_output = str(payload.get("output") or "")
        raw_error = str(payload.get("error") or "")
        exit_code = payload.get("exit_code")
        exec_ms = payload.get("execution_time_ms")

        inline_overflow: list[str] = []
        if language == "python":
            outbound_media.extend(
                _extract_ipython_images(payload, cfg.media_dir, inline_overflow)
            )
        inline_artifact_count = len(outbound_media)
        requested_total = len(output_files) + inline_artifact_count + len(inline_overflow)
        if output_files:
            (
                extra_items,
                rejected_files,
                missing_files,
                download_not_attempted,
                timed_out,
            ) = _download_output_artifacts(
                client,
                base_url=base_url,
                token=token,
                sandbox_id=sandbox_id,
                output_files=output_files,
                media_dir=cfg.media_dir,
                existing_image_count=len(outbound_media),
                deadline_monotonic=overall_deadline,
            )
            not_attempted_files = [*inline_overflow, *download_not_attempted]
            output_items.extend(extra_items)
            outbound_media.extend(extra_items)
        else:
            not_attempted_files = inline_overflow

        img_items = [it for it in outbound_media if it.kind == "image"]
        file_items = [it for it in outbound_media if it.kind == "file"]
        inline_image_missing = (
            language == "python"
            and not outbound_media
            and not output_files
            and bool(_PY_IMAGE_CODE_RE.search(code))
        )
        outputs_unavailable = (
            bool(output_files)
            and not output_items
            and bool(missing_files or rejected_files)
        )
        degraded_artifacts = bool(
            missing_files
            or not_attempted_files
            or outputs_unavailable
            or inline_image_missing
            or timed_out
        )
        progress_msg, sent_count, requested_count, remaining_files, partial = (
            _format_media_progress(
                outbound_media,
                output_files,
                missing_files,
                not_attempted_files,
                requested_total=requested_total,
            )
        )

        out_text = _truncate(raw_output)
        err_text = _truncate(raw_error, limit=1800)

        parts: list[str] = []
        if uploaded_ws_path:
            parts.append(f"[已载入输入图片至 {uploaded_ws_path}]")
        if out_text:
            parts.append(f"输出：\n{out_text}")
        if err_text:
            parts.append(f"错误：\n{err_text}")
        if timed_out or not_attempted_files:
            parts.append(progress_msg)
            if not_attempted_files and not timed_out:
                parts.append(
                    f"单次最多回传 {MAX_IMAGES} 张图片 / {MAX_FILES} 个文件 / {MAX_VIDEOS} 个视频；"
                    "剩余项可下次继续补发。"
                )
            if rejected_files:
                parts.append(f"以下输出文件因安全后缀或路径限制未发送：{', '.join(rejected_files)}")
        else:
            if img_items:
                if degraded_artifacts:
                    parts.append(
                        f"实际仅返回 {len(img_items)} 张图片并附带发送，但仍缺失或未产出请求的图片。"
                    )
                else:
                    parts.append(f"已生成 {len(img_items)} 张图片并自动附带发送到聊天中。")
            if file_items:
                names = "、".join(it.media_file for it in file_items)
                if degraded_artifacts:
                    parts.append(
                        f"实际仅返回 {len(file_items)} 个文件（{names}），但仍缺失或未产出请求的产物。"
                    )
                else:
                    parts.append(
                        f"已生成 {len(file_items)} 个文件（{names}）并自动作为附件发送到聊天中。"
                    )
            if missing_files:
                parts.append(f"未生成或未取回请求的输出文件：{'、'.join(missing_files)}。")
                if not outbound_media:
                    parts.append("本次没有可发送的图片/文件产物，无法生成或未产出图片，请如实说明。")
            if inline_image_missing:
                parts.append(
                    "未生成或未返回任何图片：代码执行成功但未产出内联图片，无法生成图片，请如实说明。"
                )
            if outputs_unavailable and not missing_files:
                parts.append(
                    "请求的输出文件均未生成或未能发送，本次没有可发送的图片/文件产物，无法生成或未产出图片，请如实说明。"
                )
            if rejected_files:
                parts.append(f"以下输出文件因安全后缀或路径限制未发送：{', '.join(rejected_files)}")
        if not parts:
            parts.append("执行完成（无标准输出）。" if success else "执行失败（无错误详情）。")

        ok = success and not degraded_artifacts
        if not success:
            error_code = err_text or "sandbox_execution_failed"
        elif timed_out:
            error_code = "sandbox_timeout"
        elif missing_files or inline_image_missing:
            error_code = "output_artifacts_missing"
        elif not_attempted_files:
            error_code = "output_artifacts_incomplete"
        elif outputs_unavailable:
            error_code = "output_artifacts_rejected"
        else:
            error_code = None
        summary_text = "\n".join(parts)
        return ToolResult(
            ok=ok,
            data={
                "language": language,
                "success": success,
                "exit_code": exit_code,
                "execution_time_ms": exec_ms,
                "output": out_text,
                "error": err_text,
                "degraded": degraded_artifacts,
                "partial": partial,
                "timed_out": timed_out,
                "missing_files": missing_files,
                "not_attempted_files": not_attempted_files,
                "remaining_files": remaining_files,
                "rejected_files": rejected_files,
                "requested_output_files": output_files,
                "requested_count": requested_count,
                "sent_count": sent_count,
                "inline_image_missing": inline_image_missing,
                "image_count": len(img_items),
                "file_count": len(file_items),
            },
            display_text=summary_text,
            llm_summary=summary_text,
            error=error_code,
            outbound_media=tuple(outbound_media),
        )
    except httpx.TimeoutException:
        return _timeout_result("执行")
    except httpx.HTTPStatusError as exc:
        return ToolResult(
            ok=False,
            display_text=f"代码沙箱服务返回异常状态（HTTP {exc.response.status_code}），请稍后再试。",
            error=f"sandbox_http_{exc.response.status_code}",
        )
    except Exception:
        return ToolResult(
            ok=False,
            display_text="代码沙箱暂时不可达（可能宿主机离线或服务重启中），请稍后再试。",
            error="sandbox_unreachable",
        )
    finally:
        if own_client:
            client.close()


def register_sandbox_tools(registry: ToolRegistry) -> None:
    registry.register(
        ToolSpec(
            name="run_code",
            handler=_h_run_code,
            scopes=("dm", "group"),
            expose_to_llm=True,
            skill_scoped=True,
            expensive=True,
            description=(
                "在独立隔离的 Docker 沙箱容器（Shipyard Neo）中运行代码并返回真实输出。"
                "支持 python（持久 IPython 内核，预装 numpy/pandas/matplotlib/Pillow/opencv 与中文字体，"
                "调用 plt.show() 会自动把图片发到群里）、javascript（Node.js）与 shell。"
                "也可通过 input_media_id 把当前聊天里的图片传进 /workspace 处理，或通过 output_files 回传保存的图片或安全文件附件（如 .html/.csv/.txt/.md/.json/.py/.pdf/.xlsx/.zip）。"
            ),
            parameters_schema={
                "type": "object",
                "properties": {
                    "language": {
                        "type": "string",
                        "enum": ["python", "javascript", "shell"],
                        "description": "执行语言，默认 python",
                    },
                    "code": {
                        "type": "string",
                        "description": "要执行的完整代码或 shell 命令",
                    },
                    "input_media_id": {
                        "type": "string",
                        "description": "可选：当前会话中的图片 ID（如 img_xxxx），会自动上传到 /workspace/input.<ext>",
                    },
                    "output_files": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "可选：脚本保存在 /workspace 下的相对图片或安全文件路径列表（如 ['out.png', 'game.html', 'report.csv']），自动作为图片或微信文件附件发回聊天",
                    },
                    "timeout_s": {
                        "type": "integer",
                        "description": "可选：超时秒数（1-60）",
                    },
                    "reset": {
                        "type": "boolean",
                        "description": "可选：为 true 时重置本会话沙箱环境后再执行",
                    },
                },
                "required": ["code"],
            },
        )
    )
