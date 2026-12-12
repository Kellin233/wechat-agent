"""Persona-scoped sticker library (/stickers, /存表情, /发表情, /删表情) + native LLM `send_sticker` tool."""

from __future__ import annotations

import base64
import hashlib
import json
import random
import re
import shutil
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from wechat_agent.core.tools import ToolContext, ToolRegistry, ToolSpec
from wechat_agent.storage.db import Database
from wechat_agent.types import OutboundItem, ToolResult

_IMG_EXTS = frozenset({".png", ".jpg", ".jpeg", ".gif", ".webp"})
_IMG_MIME = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
}
_SAFE_TAG_RE = re.compile(r"[^\w\u4e00-\u9fff-]+")
_TOKEN_SPLIT_RE = re.compile(r"[^\w\u4e00-\u9fff]+")
STICKER_ANTI_REPEAT_WINDOW_S = 1800.0


def _safe_pack(pack: str) -> bool:
    """A pack is a single directory component (defence-in-depth against traversal)."""
    return (
        bool(pack)
        and pack not in (".", "..")
        and "/" not in pack
        and "\\" not in pack
        and not Path(pack).is_absolute()
    )


@dataclass(frozen=True)
class StickerSelection:
    pack: str
    path: Path
    sticker_id: str
    emotion_tags: tuple[str, ...]
    caption: str
    score: int
    last_used_at: float = 0.0


def sticker_id_for(pack: str, filename: str) -> str:
    """Stable asset id derived only from pack + filename (never scope/user data)."""
    return hashlib.sha1(f"{pack}/{filename}".encode("utf-8")).hexdigest()[:16]


def _tokens(text: str) -> set[str]:
    return {t.lower() for t in _TOKEN_SPLIT_RE.split(text or "") if t}


def _default_tags(path: Path, pack: str) -> list[str]:
    tags: list[str] = []
    for raw in (path.stem.split("_", 1)[0], pack):
        tag = sanitize_tag(raw)
        if tag and tag not in tags:
            tags.append(tag)
    return tags


def _rel_path_for(stickers_root: Path, pack: str, path: Path) -> str | None:
    """Whitelist a sticker path: it must be a real file directly under `<root>/<pack>`."""
    if not _safe_pack(pack):
        return None
    try:
        base = (stickers_root / pack).resolve()
        target = path.resolve()
    except OSError:
        return None
    if not target.is_file() or target.parent != base:
        return None
    return f"{pack}/{target.name}"


def _run_captioner(
    captioner: Callable[[Path], tuple[list[str], str]],
    path: Path,
    timeout_s: float,
) -> tuple[list[str], str] | None:
    """Run an optional visual captioner without ever blocking asset ingestion."""
    result: dict[str, Any] = {}

    def _worker() -> None:
        try:
            result["value"] = captioner(path)
        except BaseException as exc:  # noqa: BLE001 - fall back to filename tags
            result["error"] = exc

    thread = threading.Thread(target=_worker, daemon=True)
    thread.start()
    thread.join(max(0.0, float(timeout_s)))
    if thread.is_alive() or "error" in result or "value" not in result:
        return None
    value = result["value"]
    if not isinstance(value, tuple) or len(value) != 2:
        return None
    raw_tags, raw_caption = value
    if isinstance(raw_tags, str):
        raw_tags = [raw_tags]
    tags = [t for t in (sanitize_tag(str(x)) for x in (raw_tags or [])) if t]
    return tags, str(raw_caption or "")[:200]


def _strip_json_fence(text: str) -> str:
    s = (text or "").strip()
    if s.startswith("```"):
        s = s.strip("`").strip()
        if s.lower().startswith("json"):
            s = s[4:].strip()
    return s


def make_vision_captioner(
    provider: Any, *, timeout_s: float = 6.0
) -> Callable[[Path], tuple[list[str], str]]:
    """Adapt the existing vision-capable provider into an optional sticker captioner.

    Returns `(emotion_tags, caption)`. Any malformed/unsupported response raises so
    `_run_captioner` falls back to filename/pack tags without blocking ingestion.
    """

    def _caption(path: Path) -> tuple[list[str], str]:
        mime = _IMG_MIME.get(path.suffix.lower(), "image/jpeg")
        b64 = base64.b64encode(path.read_bytes()).decode("ascii")
        resp = provider.chat(
            instructions=(
                "你是表情包语义标注助手。只输出单行 JSON："
                '{"tags":["情绪词1","情绪词2"],"caption":"不超过40字的客观画面描述"}，'
                "不要输出任何其它内容。"
            ),
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "为这张表情包标注 1-3 个情绪/氛围标签和一句简短描述。"},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:{mime};base64,{b64}"},
                        },
                    ],
                }
            ],
            tools=(),
            timeout_s=timeout_s,
        )
        obj = json.loads(_strip_json_fence(resp.content))
        if not isinstance(obj, dict):
            raise ValueError("captioner returned non-object")
        raw_tags = obj.get("tags") or []
        if isinstance(raw_tags, str):
            raw_tags = [raw_tags]
        return [str(t) for t in raw_tags][:3], str(obj.get("caption") or "")

    return _caption


def index_sticker(
    db: Database,
    stickers_root: Path,
    *,
    pack: str,
    path: Path,
    captioner: Callable[[Path], tuple[list[str], str]] | None = None,
    captioner_timeout_s: float = 2.0,
) -> str | None:
    """Upsert one sticker's asset metadata (persona-shared; never scope-specific)."""
    rel_path = _rel_path_for(stickers_root, pack, path)
    if rel_path is None:
        return None
    tags = _default_tags(path, pack)
    caption = ""
    if captioner is not None:
        captioned = _run_captioner(captioner, path, captioner_timeout_s)
        if captioned is not None:
            extra_tags, caption = captioned
            for tag in extra_tags:
                if tag not in tags:
                    tags.append(tag)
    sticker_id = sticker_id_for(pack, path.name)
    now = time.time()
    with db.transaction() as conn:
        conn.execute(
            "DELETE FROM sticker_index WHERE rel_path = ? AND sticker_id != ?",
            (rel_path, sticker_id),
        )
        conn.execute(
            """
            INSERT INTO sticker_index (sticker_id, pack, rel_path, emotion_tags, caption, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(sticker_id) DO UPDATE SET
                pack = excluded.pack,
                rel_path = excluded.rel_path,
                emotion_tags = excluded.emotion_tags,
                caption = excluded.caption
            """,
            (sticker_id, pack, rel_path, json.dumps(tags, ensure_ascii=False), caption, now),
        )
    return sticker_id


def _persona_files(stickers_root: Path, persona: str) -> list[tuple[str, Path]]:
    files: list[tuple[str, Path]] = []
    for pack in dict.fromkeys((persona, "common")):
        if not _safe_pack(pack):
            continue
        pack_dir = stickers_root / pack
        if not pack_dir.is_dir():
            continue
        for p in sorted(pack_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in _IMG_EXTS:
                files.append((pack, p))
    return files


def _indexed_candidates(db: Database, stickers_root: Path, persona: str) -> list[tuple[Path, dict[str, Any]]]:
    out: list[tuple[Path, dict[str, Any]]] = []
    for pack, path in _persona_files(stickers_root, persona):
        rel_path = f"{pack}/{path.name}"
        with db.read() as conn:
            row = conn.execute(
                "SELECT sticker_id, pack, rel_path, emotion_tags, caption FROM sticker_index WHERE rel_path = ?",
                (rel_path,),
            ).fetchone()
        if row is None:
            if index_sticker(db, stickers_root, pack=pack, path=path) is None:
                continue
            with db.read() as conn:
                row = conn.execute(
                    "SELECT sticker_id, pack, rel_path, emotion_tags, caption FROM sticker_index WHERE rel_path = ?",
                    (rel_path,),
                ).fetchone()
        if row is not None:
            out.append((path, dict(row)))
    return out


def _load_usage(db: Database, scope_id: str, sticker_ids: list[str]) -> dict[str, float]:
    if not sticker_ids:
        return {}
    # Query by scope only, then filter in Python: avoids SQLite's host-dependent
    # MAX_VARIABLE_NUMBER limit when a large persona library is indexed.
    wanted = set(sticker_ids)
    with db.read() as conn:
        rows = conn.execute(
            "SELECT sticker_id, last_used_at FROM sticker_usage WHERE scope_id = ?",
            (scope_id,),
        ).fetchall()
    return {
        str(r["sticker_id"]): float(r["last_used_at"] or 0.0)
        for r in rows
        if str(r["sticker_id"]) in wanted
    }


def _score_sticker(row: dict[str, Any], query: str, filename: str) -> int:
    q = sanitize_tag(query)
    if not q:
        return 0
    try:
        tags = [sanitize_tag(str(t)) for t in json.loads(row.get("emotion_tags") or "[]")]
    except Exception:
        tags = []
    tags = [t for t in tags if t]
    score = 0
    if q in tags:
        score = 3
    else:
        for tag in tags:
            if q in tag or tag in q:
                score = 2
                break
    haystack = f"{row.get('caption') or ''} {filename}".strip().lower()
    if q.lower() in haystack:
        score = max(score, 1)
    elif _tokens(q) & _tokens(haystack):
        score = max(score, 1)
    return score


def _rank_stickers(
    db: Database,
    stickers_root: Path,
    persona: str,
    scope_id: str,
    query: str,
) -> list[StickerSelection]:
    candidates = _indexed_candidates(db, stickers_root, persona)
    usage = _load_usage(db, scope_id, [str(row["sticker_id"]) for _, row in candidates])
    ranked: list[StickerSelection] = []
    for path, row in candidates:
        score = _score_sticker(row, query, path.stem)
        if score <= 0:
            continue
        sticker_id = str(row["sticker_id"])
        try:
            tags = tuple(
                t for t in (sanitize_tag(str(x)) for x in json.loads(row.get("emotion_tags") or "[]")) if t
            )
        except Exception:
            tags = ()
        ranked.append(
            StickerSelection(
                pack=str(row["pack"]),
                path=path,
                sticker_id=sticker_id,
                emotion_tags=tags,
                caption=str(row.get("caption") or ""),
                score=score,
                last_used_at=usage.get(sticker_id, 0.0),
            )
        )
    ranked.sort(key=lambda s: (-s.score, s.last_used_at, s.sticker_id))
    return ranked


def _pick_state(
    db: Database,
    stickers_root: Path,
    persona: str,
    scope_id: str,
    query: str,
    now: float,
    window_s: float,
) -> tuple[StickerSelection | None, bool]:
    ranked = _rank_stickers(db, stickers_root, persona, scope_id, query)
    if not ranked:
        return None, False
    cutoff = now - float(window_s)
    for selection in ranked:
        if window_s <= 0 or selection.last_used_at <= 0 or selection.last_used_at < cutoff:
            return selection, True
    return None, True


def resolve_sticker_selection(
    db: Database,
    stickers_root: Path,
    persona: str,
    scope_id: str,
    query: str,
    now: float | None = None,
    window_s: float = STICKER_ANTI_REPEAT_WINDOW_S,
) -> StickerSelection | None:
    """Pick a semantically matching sticker not recently sent in this scope."""
    now = time.time() if now is None else float(now)
    return _pick_state(db, stickers_root, persona, scope_id, query, now, window_s)[0]


def pick_sticker_semantic(
    db: Database,
    stickers_root: Path,
    persona: str,
    scope_id: str,
    query: str,
    now: float | None = None,
    window_s: float = STICKER_ANTI_REPEAT_WINDOW_S,
) -> tuple[str, Path] | None:
    selection = resolve_sticker_selection(
        db, stickers_root, persona, scope_id, query, now=now, window_s=window_s
    )
    return (selection.pack, selection.path) if selection is not None else None


def record_sticker_usage(
    db: Database,
    sticker_id: str,
    scope_id: str,
    now: float | None = None,
) -> None:
    """Atomically bump this scope's usage counter; never touches other scopes."""
    now = time.time() if now is None else float(now)
    with db.transaction() as conn:
        conn.execute(
            """
            INSERT INTO sticker_usage (sticker_id, scope_id, usage_count, last_used_at)
            VALUES (?, ?, 1, ?)
            ON CONFLICT(sticker_id, scope_id) DO UPDATE SET
                usage_count = sticker_usage.usage_count + 1,
                last_used_at = excluded.last_used_at
            """,
            (sticker_id, scope_id, now),
        )


def sanitize_tag(tag: str) -> str:
    return _SAFE_TAG_RE.sub("", tag.strip())[:24]


def _current_persona(ctx: ToolContext) -> str:
    default = ctx.config.default_persona if ctx.config else "assistant"
    with ctx.db.read() as conn:
        row = conn.execute("SELECT persona FROM scopes WHERE scope_id = ?", (ctx.scope.scope_id,)).fetchone()
    return str(row["persona"] or default) if row else default


def _stickers_root(ctx: ToolContext) -> Path:
    return ctx.config.stickers_dir if ctx.config else Path("./data/stickers")


def list_persona_stickers(stickers_root: Path, persona: str) -> dict[str, list[tuple[str, Path]]]:
    """Return `{tag: [(pack_name, file_path), ...]}` for `persona` + optional `common`."""
    tags: dict[str, list[tuple[str, Path]]] = {}
    for pack in (persona, "common"):
        if not _safe_pack(pack):
            continue
        pack_dir = stickers_root / pack
        if not pack_dir.is_dir():
            continue
        for p in sorted(pack_dir.iterdir()):
            if not p.is_file() or p.suffix.lower() not in _IMG_EXTS:
                continue
            # Filename convention: `<tag>.png` or `<tag>_2.png`
            tag = p.stem.split("_", 1)[0]
            if tag:
                tags.setdefault(tag, []).append((pack, p))
    return tags


def pick_sticker(stickers_root: Path, persona: str, tag: str) -> tuple[str, Path] | None:
    catalog = list_persona_stickers(stickers_root, persona)
    if not catalog:
        return None
    q = sanitize_tag(tag)
    if q in catalog:
        return random.choice(catalog[q])
    for k, items in catalog.items():
        if q and (q in k or k in q):
            return random.choice(items)
    return None


def pending_upload_key(scope_id: str, user_id: str) -> str:
    return f"pending_sticker:{scope_id}:{user_id}"


def consume_pending_sticker_upload(
    *,
    db: Database,
    stickers_root: Path,
    scope_id: str,
    user_id: str,
    persona: str,
    src_image_path: Path,
    provider: Any | None = None,
) -> tuple[str, Path] | None:
    """If admin previously armed `/存表情 <tag>`, save the uploaded image and clear the arm.

    When a vision-capable `provider` is supplied, the new asset is indexed with semantic
    emotion tags + caption; failures/timeouts fall back to filename/pack tags.
    """
    if not _safe_pack(persona):
        return None
    key = pending_upload_key(scope_id, user_id)
    with db.transaction() as conn:
        row = conn.execute("SELECT value FROM kv_state WHERE key = ?", (key,)).fetchone()
        if row is None:
            return None
        meta = json.loads(row["value"])
        conn.execute("DELETE FROM kv_state WHERE key = ?", (key,))
        if time.time() - float(meta.get("created_at") or 0) > 180.0:
            return None
        tag = sanitize_tag(str(meta.get("tag") or ""))
        if not tag:
            return None

    pack_dir = stickers_root / persona
    pack_dir.mkdir(parents=True, exist_ok=True)
    ext = src_image_path.suffix.lower() if src_image_path.suffix.lower() in _IMG_EXTS else ".jpg"
    existing = list(pack_dir.glob(f"{tag}*"))
    fname = f"{tag}{ext}" if not existing else f"{tag}_{len(existing) + 1}{ext}"
    dst = pack_dir / fname
    shutil.copy2(src_image_path, dst)
    captioner = make_vision_captioner(provider) if provider is not None else None
    try:
        index_sticker(
            db,
            stickers_root,
            pack=persona,
            path=dst,
            captioner=captioner,
            captioner_timeout_s=8.0 if captioner is not None else 2.0,
        )
    except Exception:
        pass  # Ingestion must never fail because metadata indexing failed.
    return tag, dst


def _h_list_stickers(ctx: ToolContext, _args: dict[str, Any]) -> ToolResult:
    persona = _current_persona(ctx)
    catalog = list_persona_stickers(_stickers_root(ctx), persona)
    if not catalog:
        msg = f"人设「{persona}」还没有表情包，管理员可在私聊用 `/存表情 标签` 添加。"
        return ToolResult(ok=True, data={"persona": persona, "tags": []}, display_text=msg, llm_summary=msg)
    summary = "、".join(f"{k}({len(v)})" for k, v in sorted(catalog.items()))
    text = f"🎭 人设「{persona}」表情包库（共 {len(catalog)} 个标签）：\n{summary}"
    return ToolResult(
        ok=True,
        data={"persona": persona, "tags": sorted(catalog.keys())},
        display_text=text,
        llm_summary=f"可用表情包标签：{', '.join(sorted(catalog.keys()))}",
    )


def _h_send_sticker(ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
    tag = str(args.get("tag") or ctx.raw_args).strip()
    persona = _current_persona(ctx)
    root = _stickers_root(ctx)
    avail = sorted(list_persona_stickers(root, persona).keys())
    if not tag:
        if not avail:
            msg = f"人设「{persona}」还没有表情包。"
        else:
            msg = f"可用表情包标签：{', '.join(avail)}"
        return ToolResult(ok=True, data={"persona": persona, "tags": avail}, display_text=msg, llm_summary=msg)

    scope_id = ctx.scope.scope_id
    now = time.time()
    selection, had_match = _pick_state(
        ctx.db, root, persona, scope_id, tag, now, STICKER_ANTI_REPEAT_WINDOW_S
    )
    if selection is None and not had_match:
        # Backward-compatible fallback for rows/files not yet indexed.
        legacy = pick_sticker(root, persona, tag)
        if legacy is not None:
            pack, path = legacy
            sticker_id = index_sticker(ctx.db, root, pack=pack, path=path) or sticker_id_for(
                pack, path.name
            )
            used = _load_usage(ctx.db, scope_id, [sticker_id]).get(sticker_id, 0.0)
            if (
                STICKER_ANTI_REPEAT_WINDOW_S <= 0
                or used <= 0
                or used < now - STICKER_ANTI_REPEAT_WINDOW_S
            ):
                selection = StickerSelection(
                    pack=pack,
                    path=path,
                    sticker_id=sticker_id,
                    emotion_tags=tuple(_default_tags(path, pack)),
                    caption="",
                    score=1,
                    last_used_at=used,
                )
            else:
                had_match = True
    if selection is None:
        if had_match:
            return ToolResult(
                ok=False,
                display_text="这张表情包刚发过，换个情绪或等一会儿再发吧。",
                llm_summary="该表情在 30 分钟内已经发过，请改发文字或换一个标签。",
                error="sticker_recently_sent",
            )
        avail_note = f"；可用标签：{', '.join(avail)}" if avail else "（当前表情库为空）"
        return ToolResult(
            ok=False,
            display_text=f"人设「{persona}」里没找到「{tag}」表情包，发 `/stickers` 查看可用标签。",
            llm_summary=f"未找到标签「{tag}」对应的表情包{avail_note}",
            error="sticker_not_found",
        )
    record_sticker_usage(ctx.db, selection.sticker_id, scope_id, now=now)
    item = OutboundItem(
        kind="image",
        media_url=f"/wechat/agent/stickers/{selection.pack}/{selection.path.name}",
        media_file=f"{selection.pack}_{selection.path.name}",
    )
    return ToolResult(
        ok=True,
        data={
            "pack": selection.pack,
            "file": selection.path.name,
            "tag": tag,
            "sticker_id": selection.sticker_id,
            "tags": list(selection.emotion_tags),
        },
        display_text="",
        llm_summary=f"已附带发送「{tag}」表情包（{selection.pack}/{selection.path.name}）",
        outbound_media=(item,),
    )


def _h_arm_save_sticker(ctx: ToolContext, _args: dict[str, Any]) -> ToolResult:
    tag = sanitize_tag(ctx.raw_args)
    if not tag:
        return ToolResult(ok=False, display_text="用法：/存表情 <标签>（随后发送图片或表情包即可入库）", error="invalid_tag")
    persona = _current_persona(ctx)
    key = pending_upload_key(ctx.scope.scope_id, ctx.actor.user_id)
    now = time.time()
    with ctx.db.transaction() as conn:
        conn.execute(
            """
            INSERT INTO kv_state (key, value, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at
            """,
            (key, json.dumps({"tag": tag, "persona": persona, "created_at": now}, ensure_ascii=False), now),
        )
    return ToolResult(
        ok=True,
        display_text=f"📸 请在 3 分钟内直接发一张图片或表情包，会自动存进人设「{persona}」的「{tag}」标签下！",
    )


def _h_delete_sticker(ctx: ToolContext, _args: dict[str, Any]) -> ToolResult:
    tag = sanitize_tag(ctx.raw_args)
    if not tag:
        return ToolResult(ok=False, display_text="用法：/删表情 <标签>", error="invalid_tag")
    persona = _current_persona(ctx)
    if not _safe_pack(persona):
        return ToolResult(ok=False, display_text="人设目录不合法。", error="invalid_persona")
    pack_dir = _stickers_root(ctx) / persona
    targets: list[Path] = []
    if pack_dir.is_dir():
        for p in list(pack_dir.iterdir()):
            if p.is_file() and p.stem.split("_", 1)[0] == tag:
                targets.append(p)
    if not targets:
        return ToolResult(ok=False, display_text=f"人设「{persona}」下未找到标签「{tag}」。", error="not_found")

    # Purge asset metadata and per-scope usage so a re-uploaded same-name file
    # can never inherit a stale "recently sent" window.
    with ctx.db.transaction() as conn:
        for p in targets:
            sticker_id = sticker_id_for(persona, p.name)
            conn.execute(
                "DELETE FROM sticker_index WHERE rel_path = ?", (f"{persona}/{p.name}",)
            )
            conn.execute("DELETE FROM sticker_usage WHERE sticker_id = ?", (sticker_id,))
    for p in targets:
        p.unlink(missing_ok=True)
    return ToolResult(
        ok=True,
        display_text=f"已删除人设「{persona}」下标签「{tag}」的 {len(targets)} 张表情包。",
    )


def register_sticker_tools(registry: ToolRegistry) -> None:
    registry.register(
        ToolSpec(
            name="list_stickers",
            commands=("/stickers", "/表情"),
            expose_to_llm=False,
            help_group="表情包",
            help_usage="/stickers",
            help_desc="查看当前人设可用表情包标签",
            handler=_h_list_stickers,
        )
    )
    registry.register(
        ToolSpec(
            name="send_sticker",
            commands=("/发表情",),
            expose_to_llm=True,
            help_group="表情包",
            help_usage="/发表情 <标签>",
            help_desc="发送指定标签的表情包",
            description="在回复中附带发送当前人设的表情包（不传 tag 或未命中时会返回可用标签列表）。",
            parameters_schema={
                "type": "object",
                "properties": {"tag": {"type": "string", "description": "可选：表情包标签，如 开心、害羞、惊讶；留空返回可用标签"}},
                "additionalProperties": False,
            },
            handler=_h_send_sticker,
        )
    )
    registry.register(
        ToolSpec(
            name="save_sticker",
            commands=("/存表情",),
            scopes=("dm",),
            admin_only=True,
            help_group="表情包",
            help_usage="/存表情 <标签>",
            help_desc="保存下一张发送的图片/表情包到当前人设库",
            handler=_h_arm_save_sticker,
        )
    )
    registry.register(
        ToolSpec(
            name="delete_sticker",
            commands=("/删表情",),
            scopes=("dm",),
            admin_only=True,
            help_group="表情包",
            help_usage="/删表情 <标签>",
            help_desc="删除当前人设下指定标签的表情包",
            handler=_h_delete_sticker,
        )
    )
