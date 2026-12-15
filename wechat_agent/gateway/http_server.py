"""Thin HTTP Gateway compatible with the Windows WeChat `adapter.py` protocol.

Endpoints:
- GET  /health
- POST /wechat/agent/heartbeat
- POST /wechat/agent/events
- GET  /wechat/agent/next?wait=20
- POST /wechat/agent/result
- GET  /wechat/agent/media/<filename>
"""

from __future__ import annotations

import base64
import json
import mimetypes
import shutil
import signal
import threading
import time
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from wechat_agent.config import AgentConfig
from wechat_agent.core.preprocess import resolve_safe_media_path
from wechat_agent.core.session import SessionRuntime
from wechat_agent.core.tools import ToolRegistry
from wechat_agent.providers.codex_responses import CodexResponsesProvider
from wechat_agent.providers.openai_compat import OpenAICompatProvider
from wechat_agent.storage.db import Database
from wechat_agent.tools.all import register_all_tools
from wechat_agent.types import InboundEvent, MediaAttachment


def build_runtime(config: AgentConfig, db: Database | None = None) -> SessionRuntime:
    config.data_dir.mkdir(parents=True, exist_ok=True)
    config.media_dir.mkdir(parents=True, exist_ok=True)
    config.stickers_dir.mkdir(parents=True, exist_ok=True)
    db = db if db is not None else Database(config.db_path)

    planner_provider: Any = None
    if config.provider == "openai_compat":
        provider: Any = OpenAICompatProvider(
            base_url=config.openai_base_url,
            api_key=config.openai_api_key,
            model=config.openai_model,
        )
        if config.planner_model:
            planner_provider = OpenAICompatProvider(
                base_url=config.openai_base_url,
                api_key=config.openai_api_key,
                model=config.planner_model,
            )
    else:
        provider = CodexResponsesProvider(
            auth_path=config.codex_auth_path,
            model=config.codex_model,
            reasoning_effort=config.codex_reasoning_effort,
            url=config.codex_url,
        )
        if config.planner_model:
            planner_provider = CodexResponsesProvider(
                auth_path=config.codex_auth_path,
                model=config.planner_model,
                reasoning_effort="low",
                url=config.codex_url,
            )

    registry = ToolRegistry()
    register_all_tools(registry, config=config)
    return SessionRuntime(
        config=config,
        db=db,
        provider=provider,
        planner_provider=planner_provider,
        registry=registry,
    )


def make_http_server(
    runtime: SessionRuntime,
    *,
    host: str | None = None,
    port: int | None = None,
    test_peer: str = "",
    allowed_peers: frozenset[str] | None = None,
) -> ThreadingHTTPServer:
    bind_host = host if host is not None else runtime.config.host
    bind_port = port if port is not None else runtime.config.port
    expected_token = runtime.config.agent_token

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            ts = time.strftime("%Y-%m-%d %H:%M:%S")
            print(f"[{ts}] {self.client_address[0]} - {format % args}", flush=True)

        def _send_json(self, status: int, body: dict[str, Any], *, close: bool = False) -> None:
            raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            if close:
                self.send_header("Connection", "close")
                self.close_connection = True
            self.end_headers()
            self.wfile.write(raw)

        def _check_auth(self) -> bool:
            if not expected_token:
                return True
            auth = self.headers.get("Authorization") or ""
            if auth == f"Bearer {expected_token}":
                return True
            self._send_json(HTTPStatus.UNAUTHORIZED, {"ok": False, "error": "unauthorized"}, close=True)
            return False

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length") or "0")
            raw = self.rfile.read(length) if length > 0 else b"{}"
            data = json.loads(raw.decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError("JSON body must be an object")
            return data

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path == "/health":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "ok": True,
                        "version": "2.0.0a1",
                        "provider": runtime.config.provider,
                        "enabledGroups": len(runtime.enabled_group_ids()),
                    },
                )
                return

            if not self._check_auth():
                return

            if parsed.path == "/wechat/agent/next":
                qs = parse_qs(parsed.query)
                wait_s = min(30.0, max(0.0, float((qs.get("wait") or ["20"])[0])))
                cmd = runtime.poll_next_outbound(wait_seconds=wait_s)
                self._send_json(HTTPStatus.OK, {"ok": True, "command": cmd})
                return

            if parsed.path == "/wechat/agent/admin/evolution/drafts":
                qs = parse_qs(parsed.query)
                st = (qs.get("status") or [""])[0].strip() or None
                try:
                    lim = int((qs.get("limit") or ["20"])[0])
                except ValueError:
                    lim = 20
                drafts = runtime.evolution_store.list_drafts(status=st, limit=lim)
                self._send_json(
                    HTTPStatus.OK,
                    {"ok": True, "drafts": [d.to_dict() for d in drafts]},
                )
                return

            if parsed.path == "/wechat/agent/admin/evolution/status":
                self._send_json(HTTPStatus.OK, {"ok": True, **runtime.evolution_status()})
                return

            if parsed.path.startswith("/wechat/agent/media/"):
                fname = unquote(parsed.path.removeprefix("/wechat/agent/media/"))
                if not fname or "/" in fname or "\\" in fname or ".." in fname:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "invalid_filename"})
                    return
                target = resolve_safe_media_path(runtime.config.media_dir, str(runtime.config.media_dir / fname))
                if target is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "not_found"})
                    return
                fsize = target.stat().st_size
                mime, _ = mimetypes.guess_type(str(target))
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", mime or "application/octet-stream")
                self.send_header("Content-Length", str(fsize))
                self.end_headers()
                with target.open("rb") as fh:
                    shutil.copyfileobj(fh, self.wfile, length=65536)
                return

            if parsed.path.startswith("/wechat/agent/stickers/"):
                rel = unquote(parsed.path.removeprefix("/wechat/agent/stickers/"))
                parts = [p for p in rel.split("/") if p]
                if len(parts) != 2 or any(".." in p or "\\" in p for p in parts):
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "invalid_sticker_path"})
                    return
                target = (runtime.config.stickers_dir / parts[0] / parts[1]).resolve()
                if not str(target).startswith(str(runtime.config.stickers_dir.resolve())) or not target.is_file():
                    self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "not_found"})
                    return
                raw = target.read_bytes()
                mime, _ = mimetypes.guess_type(str(target))
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", mime or "application/octet-stream")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "not_found"})

        def do_POST(self) -> None:  # noqa: N802
            if not self._check_auth():
                return
            parsed = urlparse(self.path)
            try:
                body = self._read_json()
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
                return

            if test_peer or allowed_peers is not None:
                peer = body.get("conversationId")
                allowed = parsed.path == "/wechat/agent/result" or (
                    parsed.path in ("/wechat/agent/events", "/wechat/agent/voice-policy")
                    and isinstance(peer, str) and bool(peer)
                    and (peer == test_peer if test_peer else peer in allowed_peers)
                    and (
                        (peer.endswith("@chatroom") and (
                            parsed.path.endswith("voice-policy")
                            or (body.get("isGroup") and body.get("senderId")
                                and body.get("senderId") != peer)
                        ))
                        or (not peer.endswith("@chatroom") and not body.get("isGroup")
                            and body.get("senderId", peer) == peer)
                    )
                )
                if not allowed:
                    self._send_json(HTTPStatus.FORBIDDEN, {"ok": False, "error": "outside_voice_test"})
                    return

            if parsed.path == "/wechat/agent/heartbeat":
                res = runtime.sync_heartbeat(
                    startup=bool(body.get("startup")),
                    self_nick=str(body.get("selfNick") or ""),
                    groups=body.get("groups") or (),
                )
                self._send_json(HTTPStatus.OK, res)
                return

            if parsed.path == "/wechat/agent/result":
                cid = str(body.get("commandId") or "").strip()
                ok_flag = bool(body.get("ok"))
                err = str(body.get("error") or "")
                found = runtime.ack_outbound(cid, ok=ok_flag, error=err)
                self._send_json(HTTPStatus.OK, {"ok": found})
                return

            if parsed.path == "/wechat/agent/admin/notify":
                res = runtime.notify_admin(str(body.get("text") or ""))
                status = HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_REQUEST
                self._send_json(status, res)
                return

            if parsed.path == "/wechat/agent/admin/evolution/diagnose":
                try:
                    lim = int(body.get("limit") or 20)
                except (TypeError, ValueError):
                    lim = 20
                res = runtime.run_evolution_diagnosis(limit=lim)
                status = HTTPStatus.OK if res.get("ok") else HTTPStatus.INTERNAL_SERVER_ERROR
                self._send_json(status, res)
                return

            if parsed.path == "/wechat/agent/admin/evolution/drafts/create":
                title = str(body.get("title") or "").strip()
                summary = str(body.get("summary") or "").strip()
                if not title or not summary:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "missing_title_or_summary"})
                    return
                raw_files = body.get("suspectedFiles")
                sfiles = (
                    [str(f).strip() for f in raw_files if isinstance(f, str) and str(f).strip()]
                    if isinstance(raw_files, list)
                    else []
                )
                draft, created = runtime.evolution_store.upsert_draft(
                    fingerprint=str(body.get("fingerprint") or ""),
                    classification=str(body.get("classification") or "L3_FEATURE").strip().upper(),
                    title=title,
                    summary=summary,
                    root_cause_hypothesis=str(body.get("rootCauseHypothesis") or ""),
                    repro_steps=str(body.get("reproSteps") or ""),
                    expected_behavior=str(body.get("expectedBehavior") or ""),
                    actual_behavior=str(body.get("actualBehavior") or ""),
                    suspected_files=sfiles,
                    suggested_test=str(body.get("suggestedTest") or ""),
                    allow_feature_pending=True,
                )
                self._send_json(HTTPStatus.OK, {"ok": True, "created": created, "draft": draft.to_dict()})
                return

            if parsed.path == "/wechat/agent/admin/evolution/drafts/update":
                draft_id = str(body.get("draftId") or "").strip()
                if not draft_id:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "missing_draftId"})
                    return
                try:
                    updated = runtime.evolution_store.update_draft(
                        draft_id,
                        status=body.get("status"),
                        github_issue_number=body.get("githubIssueNumber"),
                        github_issue_url=body.get("githubIssueUrl"),
                        github_pr_number=body.get("githubPrNumber"),
                        github_pr_url=body.get("githubPrUrl"),
                        reviewer_note=body.get("reviewerNote"),
                    )
                except ValueError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
                    return
                if updated is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "draft_not_found"})
                    return
                self._send_json(HTTPStatus.OK, {"ok": True, "draft": updated.to_dict()})
                return

            if parsed.path == "/wechat/agent/voice-policy":
                cid = str(body.get("conversationId") or "").strip()
                group = cid.endswith("@chatroom")
                scope_id = ("group:" if group else "dm:") + cid
                enabled = bool(cid and (not group or runtime.is_group_enabled(cid))
                               and runtime.speech.enabled(scope_id, "input"))
                self._send_json(HTTPStatus.OK, {
                    "input": enabled,
                    "all": enabled and group and runtime.speech.enabled(scope_id, "all"),
                })
                return

            if parsed.path == "/wechat/agent/events":
                event_id = str(body.get("eventId") or f"evt-{uuid.uuid4().hex[:16]}")
                conv_id = str(body.get("conversationId") or "").strip()
                if not conv_id:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "missing_conversationId"})
                    return

                is_group = bool(body.get("isGroup")) or conv_id.endswith("@chatroom")
                raw_mode = body.get("ingestMode")
                if raw_mode is None or str(raw_mode).strip() == "":
                    ingest_mode = "live"
                else:
                    ingest_mode_norm = str(raw_mode).strip().lower()
                    if ingest_mode_norm not in ("live", "backfill"):
                        self._send_json(
                            HTTPStatus.BAD_REQUEST,
                            {"ok": False, "error": "invalid_ingestMode"},
                        )
                        return
                    ingest_mode = ingest_mode_norm

                # Enforce scope authorization BEFORE persisting any media or member metadata to disk
                if is_group and not runtime.is_group_enabled(conv_id):
                    self._send_json(HTTPStatus.OK, {"ok": True, "created": False, "ambient": True, "reason": "group_not_enabled"})
                    return

                media_list: list[MediaAttachment] = []
                img_b64 = str(body.get("imageBase64") or "").strip()
                if img_b64:
                    mime = str(body.get("imageMime") or "image/jpeg")
                    ext = ".png" if "png" in mime else ".jpg"
                    try:
                        img_bytes = base64.b64decode(img_b64)
                        runtime.config.media_dir.mkdir(parents=True, exist_ok=True)
                        media_id = ""
                        img_path: Path | None = None
                        for _ in range(4):
                            cand_id = f"img_{uuid.uuid4().hex}"
                            cand_path = runtime.config.media_dir / f"{cand_id}{ext}"
                            try:
                                with open(cand_path, "xb") as fh:
                                    fh.write(img_bytes)
                                media_id = cand_id
                                img_path = cand_path
                                break
                            except FileExistsError:
                                continue
                        if img_path is not None:
                            mkind = "sticker" if str(body.get("mediaKind") or "") == "sticker" else "image"
                            media_list.append(
                                MediaAttachment(
                                    kind=mkind,
                                    mime=mime,
                                    local_path=str(img_path),
                                    media_id=media_id,
                                )
                            )
                    except Exception:
                        pass

                raw_mentioned = body.get("mentionedUserIds")
                mentioned_uids = (
                    tuple(str(u).strip() for u in raw_mentioned if isinstance(u, str) and u.strip())
                    if isinstance(raw_mentioned, list)
                    else ()
                )
                raw_aliases = body.get("senderAliases")
                sender_aliases = (
                    tuple(
                        str(a).strip()[:40]
                        for a in raw_aliases
                        if isinstance(a, str) and a.strip()
                    )[:8]
                    if isinstance(raw_aliases, list)
                    else ()
                )
                try:
                    src_ts = float(body.get("sourceTime") or 0.0)
                except (TypeError, ValueError):
                    src_ts = 0.0
                raw_payload = str(body.get("rawPayload") or "")
                if len(raw_payload) > 256_000:
                    raw_payload = raw_payload[:256_000]

                event = InboundEvent(
                    event_id=event_id,
                    voice_b64=str(body.get("voiceBase64") or ""),
                    voice_reference=str(body.get("voiceReference") or "").strip(),
                    conversation_id=conv_id,
                    is_group=is_group,
                    sender_id=str(body.get("senderId") or conv_id),
                    sender_name=str(body.get("senderName") or body.get("senderId") or "用户"),
                    text=str(body.get("text") or ""),
                    mentioned=bool(body.get("mentioned")),
                    group_name=str(body.get("groupName") or ""),
                    media=tuple(media_list),
                    timestamp=time.time(),
                    mentioned_user_ids=mentioned_uids,
                    sender_aliases=sender_aliases,
                    server_msg_id=str(body.get("serverMsgId") or "").strip(),
                    source_time=src_ts,
                    ingest_mode=ingest_mode,
                    raw_msg_type=str(body.get("rawMsgType") or ("legacy_text" if not raw_payload else "")).strip(),
                    raw_payload=raw_payload,
                    account_id=str(body.get("accountId") or "").strip(),
                    bot_group_nick=str(body.get("botGroupNick") or "").strip(),
                )

                # Process asynchronously so HTTP POST returns immediately to the Windows adapter
                threading.Thread(
                    target=runtime.handle_event,
                    args=(event,),
                    daemon=True,
                ).start()
                self._send_json(HTTPStatus.OK, {"ok": True, "created": True, "ambient": False})
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "not_found"})

    return ThreadingHTTPServer((bind_host, bind_port), Handler)


def main() -> None:
    config = AgentConfig.from_env()
    runtime = build_runtime(config)
    runtime.scheduler.start()
    replayed = runtime.replay_orphaned_tasks_async(max_age_s=60.0)
    if replayed:
        print(f"[wechat-agent] replaying {replayed} orphaned recent task(s)", flush=True)
    server = make_http_server(runtime)

    def _handle_sigterm(_signum: int, _frame: Any) -> None:
        print("[wechat-agent] SIGTERM received, draining in-flight turns...", flush=True)
        threading.Thread(target=server.shutdown, daemon=True, name="sigterm-shutdown").start()

    try:
        signal.signal(signal.SIGTERM, _handle_sigterm)
    except (ValueError, OSError):
        pass

    print(
        f"[wechat-agent] listening on http://{config.host}:{config.port} "
        f"provider={config.provider} db={config.db_path}",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        drained = runtime.wait_for_inflight(timeout_s=25.0)
        if not drained:
            print("[wechat-agent] shutdown drain timed out; closing anyway", flush=True)
        runtime.scheduler.stop()
        server.server_close()
        runtime.db.close()


if __name__ == "__main__":
    main()
