"""Deterministic Raw (Bronze) -> Silver preprocessing, reference resolution, and read-time folding.

Design invariants:
1. Silver (`normalized_messages`) preserves a strict 1:1 mapping per raw message (never merges
   records on write, preserving exact analytics, svrid lookup, and actor attribution).
2. Reference resolution (`svrid`) is strictly scoped to `(scope_id, account_id)` — NEVER searches
   across groups or DMs.
3. Forwarded chat logs (`type=19`) are explicitly tagged as untrusted forwarded content and
   bounded in depth/items/length; outer `actor` is never replaced by forwarded names.
4. Read-time folding (`fold_ambient_messages_for_view`) is a pure presentation transform used
   only when rendering ambient context to prevent spam floods from crowding out real context.
"""

from __future__ import annotations

import html
import re
import sqlite3
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Sequence

TZ_CN = timezone(timedelta(hours=8))
PARSER_VERSION: int = 1
MAX_RAW_PAYLOAD_CHARS: int = 120_000
MAX_FORWARD_ITEMS: int = 80
MAX_FORWARD_CHARS: int = 6_000
MAX_FORWARD_DEPTH: int = 4
MAX_QUOTE_FORWARD_CHARS: int = 4_000


@dataclass(frozen=True)
class ParsedInbound:
    msg_type: str               # text | image | sticker | quote | card | forward | file | system
    content: str
    refer_svrid: str = ""
    refer_fallback: str = ""
    refer_sender_name: str = ""
    parse_status: str = "ok"


def _xml_text(elem: ET.Element | None, path: str) -> str:
    if elem is None:
        return ""
    node = elem.find(path)
    if node is None or node.text is None:
        return ""
    return html.unescape(node.text).strip()


def _tag_fallback(fragment: str, tag: str) -> str:
    m = re.search(rf"<{tag}>(.*?)</{tag}>", fragment, re.S)
    if not m:
        return ""
    val = re.sub(r"^<!\[CDATA\[(.*)\]\]>$", r"\1", m.group(1).strip(), flags=re.S)
    return html.unescape(val).strip()


def _fmt_size(size_str: str) -> str:
    try:
        n = int(size_str)
    except (TypeError, ValueError):
        return ""
    if n <= 0:
        return ""
    if n >= 1024 * 1024:
        return f"{n / (1024 * 1024):.1f} MB"
    if n >= 1024:
        return f"{n / 1024:.0f} KB"
    return f"{n} B"


def _walk_recordinfo_elem(
    root: ET.Element,
    *,
    lines: list[str],
    budget: list[int],
    depth: int = 0,
) -> None:
    """Recursively walk `<recordinfo>` / `<datalist>` including nested `datatype=17` `<recordxml>`."""
    if depth > MAX_FORWARD_DEPTH or budget[0] <= 0 or budget[1] <= 0:
        return
    datalist = root.find("datalist")
    if datalist is None:
        datalist = root.find(".//datalist")
    if datalist is None:
        return

    indent = "  " * depth
    for item in datalist.findall("dataitem"):
        if budget[0] <= 0 or budget[1] <= 0:
            if not lines or "已截断" not in lines[-1]:
                lines.append(f"{indent}...（转发记录过长，已截断）")
            return
        dtype = (item.attrib.get("datatype") or "").strip()
        who = _xml_text(item, "sourcename") or "群友"
        when = _xml_text(item, "sourcetime")
        desc = _xml_text(item, "datadesc")
        title = _xml_text(item, "datatitle")
        link_url = _xml_text(item, "link") or _xml_text(item, "weburlitem/link")

        if dtype == "17":
            # Nested forwarded chat record (套娃聊天记录)
            sub_info = item.find("recordxml/recordinfo")
            if sub_info is None:
                sub_info = item.find("recordinfo")
            sub_xml_str = _xml_text(item, "recordxml") if sub_info is None else ""
            if sub_info is None and sub_xml_str:
                raw_sub = html.unescape(sub_xml_str).strip()
                st = raw_sub.find("<recordinfo")
                if st >= 0:
                    try:
                        sub_info = ET.fromstring(raw_sub[st:])
                    except Exception:
                        sub_info = None

            sub_count = ""
            if sub_info is not None:
                dl = sub_info.find("datalist")
                if dl is not None and dl.attrib.get("count"):
                    sub_count = f"（共{dl.attrib.get('count')}条）"

            prefix = f"{indent}[{when} {who}] " if when else f"{indent}[{who}] "
            hdr = f"{prefix}[嵌套聊天记录] {title or '聊天记录'}{sub_count}".strip()
            lines.append(hdr[:300])
            budget[0] -= 1
            budget[1] -= len(hdr[:300])

            if sub_info is not None and depth < MAX_FORWARD_DEPTH:
                before_len = len(lines)
                _walk_recordinfo_elem(sub_info, lines=lines, budget=budget, depth=depth + 1)
                if len(lines) == before_len and desc:
                    fallback_line = f"{indent}  {desc[:300]}"
                    lines.append(fallback_line)
                    budget[0] -= 1
                    budget[1] -= len(fallback_line)
            elif desc:
                fallback_line = f"{indent}  {desc[:300]}"
                lines.append(fallback_line)
                budget[0] -= 1
                budget[1] -= len(fallback_line)
            continue

        if dtype == "2":
            body = "[图片]"
        elif dtype == "4":
            body = "[视频]"
        elif dtype == "5":
            body = f"[链接] {title or desc}".strip()
            if link_url:
                body += f" ({link_url[:140]})"
        elif dtype == "8":
            body = f"[文件] {title or desc}".strip()
        else:
            body = desc or title or ""

        if not body:
            continue
        prefix = f"{indent}[{when} {who}] " if when else f"{indent}[{who}] "
        line = prefix + body[:280]
        if budget[1] - len(line) < 0:
            lines.append(f"{indent}...（转发记录过长，已截断）")
            budget[1] = 0
            return
        lines.append(line)
        budget[0] -= 1
        budget[1] -= len(line)


def _parse_recorditem_xml(record_xml: str) -> list[str]:
    """Parse nested `recorditem` XML inside a type=19 forwarded chat log (recursive, bounded & safe)."""
    raw = html.unescape(record_xml or "").strip()
    start = raw.find("<recordinfo")
    if start < 0:
        return []
    try:
        root = ET.fromstring(raw[start:])
    except Exception:
        return []

    lines: list[str] = []
    # budget = [remaining_items, remaining_chars]
    budget = [MAX_FORWARD_ITEMS, MAX_FORWARD_CHARS]
    _walk_recordinfo_elem(root, lines=lines, budget=budget, depth=0)
    return lines


def parse_wechat_appmsg_xml(raw_xml: str, *, _depth: int = 0) -> ParsedInbound | None:
    """Parse WeChat appmsg XML into structured Silver fields without losing svrid/URL/items."""
    if _depth > 2:
        return None
    raw = (raw_xml or "").strip()
    if not raw:
        return None
    xml_start = raw.find("<msg")
    if xml_start < 0:
        xml_start = raw.find("<appmsg")
    if xml_start < 0:
        return None
    fragment = raw[xml_start:]
    # WeChat sometimes embeds `<?xml version="1.0"?>` INSIDE `<msg>` (e.g. `<msg><?xml version="1.0"?><appmsg>`),
    # which causes ElementTree.fromstring to raise ParseError unless stripped first.
    clean_fragment = re.sub(r"<\?xml[^?]*\?>", "", fragment)

    appmsg: ET.Element | None = None
    try:
        root = ET.fromstring(clean_fragment)
        appmsg = root if root.tag == "appmsg" else root.find("appmsg")
    except Exception:
        appmsg = None

    app_type = _xml_text(appmsg, "type") or _tag_fallback(fragment, "type")
    title = _xml_text(appmsg, "title") or _tag_fallback(fragment, "title")
    des = _xml_text(appmsg, "des") or _tag_fallback(fragment, "des")
    url = _xml_text(appmsg, "url") or _tag_fallback(fragment, "url")
    appname = _xml_text(appmsg, "sourcedisplayname") or _tag_fallback(fragment, "sourcedisplayname")

    # Type 57: Quoted reply (引用回复)
    if app_type == "57":
        refer_svrid = _xml_text(appmsg, "refermsg/svrid") or _tag_fallback(fragment, "svrid")
        refer_type = _xml_text(appmsg, "refermsg/type")
        refer_name = _xml_text(appmsg, "refermsg/displayname") or _tag_fallback(fragment, "displayname")
        refer_raw = _xml_text(appmsg, "refermsg/content") or _tag_fallback(fragment, "content")

        if refer_type == "3":
            refer_clean = "[图片]"
        elif refer_type == "43":
            refer_clean = "[视频]"
        elif refer_type == "47":
            refer_clean = "[表情包]"
        elif "<msg" in refer_raw or "<appmsg" in refer_raw:
            nested = parse_wechat_appmsg_xml(refer_raw, _depth=_depth + 1)
            refer_clean = nested.content if nested else "[引用卡片]"
        else:
            refer_clean = refer_raw

        max_ref_len = MAX_QUOTE_FORWARD_CHARS if refer_clean.startswith("[转发聊天记录") else 300
        refer_short = refer_clean[:max_ref_len]
        who = f"{refer_name}：" if refer_name else ""
        fallback = f"{who}{refer_short}".strip() if refer_short else ""
        return ParsedInbound(
            msg_type="quote",
            content=title or "",
            refer_svrid=refer_svrid,
            refer_fallback=fallback,
            refer_sender_name=refer_name,
        )

    # Type 19 (or Type 40 oversized wrapper for 19): Forwarded chat history (合并转发聊天记录)
    if app_type == "19" or (app_type == "40" and (_xml_text(appmsg, "realinnertype") or _tag_fallback(fragment, "realinnertype")) == "19"):
        recorditem = _xml_text(appmsg, "recorditem") or _tag_fallback(fragment, "recorditem")
        items = _parse_recorditem_xml(recorditem) if recorditem else []
        header = f"[转发聊天记录（随本消息收到的外部内容）] {title}".strip()
        if items:
            body = "\n".join(items)
        elif des:
            body = des[:800]
        else:
            body = ""
        text = f"{header}\n{body}".strip() if body else header
        return ParsedInbound(msg_type="forward", content=text)

    # Type 6: File attachment (文件)
    if app_type == "6":
        totallen = _xml_text(appmsg, "appattach/totallen") or _tag_fallback(fragment, "totallen")
        sz = _fmt_size(totallen)
        meta = f"（{sz}）" if sz else ""
        return ParsedInbound(msg_type="file", content=f"[文件] {title}{meta}".strip())

    # Share cards (Xiaohongshu, Bilibili, Zhihu, WeChat articles, mini-programs, etc.)
    if title or url or des:
        label = f"[{appname}分享]" if appname else "[分享卡片]"
        lines = [f"{label} {title}".strip()]
        if des and des != title:
            lines.append(f"摘要：{des[:400]}")
        if url and not url.startswith("https://support.weixin.qq.com/"):
            lines.append(f"链接：{url}")
        return ParsedInbound(msg_type="card", content="\n".join(lines))

    return None


def preprocess_inbound(
    *,
    fallback_text: str,
    raw_msg_type: str,
    raw_payload: str,
    has_media: bool,
    media_kind: str = "",
) -> ParsedInbound:
    """Convert a Raw inbound envelope into normalized Silver fields."""
    # Never parse user-typed plain text as WeChat AppMsg XML (prevents forged refer_svrid/aliases)
    is_plain_text = (raw_msg_type or "").strip().lower() in ("文本", "text", "legacy_text")
    if not is_plain_text and raw_payload and ("<msg" in raw_payload or "<appmsg" in raw_payload):
        parsed = parse_wechat_appmsg_xml(raw_payload)
        if parsed is not None:
            return parsed

    # Legacy fallback: adapter already sent parsed text
    clean = (fallback_text or "").strip()
    if raw_msg_type in ("图片", "image") or (has_media and media_kind == "image"):
        return ParsedInbound(msg_type="image", content=clean or "[图片]")
    if raw_msg_type in ("动画表情", "sticker") or (has_media and media_kind == "sticker"):
        return ParsedInbound(msg_type="sticker", content=clean or "[表情包]")
    if raw_msg_type in ("视频", "video"):
        return ParsedInbound(msg_type="video", content=clean or "[视频]")
    if raw_msg_type in ("语音", "voice"):
        return ParsedInbound(msg_type="voice", content=clean or "[语音]")
    return ParsedInbound(msg_type="text", content=clean)


def resolve_safe_media_path(media_root: Path, raw_path: str) -> Path | None:
    """Resolve `raw_path` and verify it stays strictly inside `media_root` (blocks sibling-prefix/symlinks)."""
    text = (raw_path or "").strip()
    if not text:
        return None
    try:
        root = media_root.resolve()
        target = Path(text).resolve()
        if not target.is_relative_to(root):
            return None
        if not target.is_file():
            return None
        return target
    except (OSError, ValueError):
        return None


def resolve_reference_in_scope(
    conn: sqlite3.Connection,
    *,
    scope_id: str,
    account_id: str,
    refer_svrid: str,
) -> tuple[str, str, str, str, str]:
    """Resolve a quoted `refer_svrid` STRICTLY within `(account_id, scope_id)`.

    Returns `(refer_event_id, refer_summary, refer_media_id, refer_media_path, refer_media_mime)`.
    NEVER performs cross-scope or cross-account lookup.
    """
    svrid = (refer_svrid or "").strip()
    if not svrid:
        return "", "", "", "", ""

    row = conn.execute(
        """
        SELECT event_id, sender_name, msg_type, content, media_id, media_path, media_mime, media_summary
        FROM normalized_messages
        WHERE account_id = ? AND scope_id = ? AND server_msg_id = ?
        ORDER BY id DESC LIMIT 1
        """,
        (account_id or "", scope_id, svrid),
    ).fetchone()

    if row is None:
        return "", "", "", "", ""

    who = str(row["sender_name"] or "群友")
    content = str(row["content"] or "").strip()
    media_id = str(row["media_id"] or "")
    media_path = str(row["media_path"] or "")
    media_mime = str(row["media_mime"] or "")
    media_summary = str(row["media_summary"] or "").strip()

    if media_id:
        desc = f": {media_summary}" if media_summary else ""
        summary = f"{who}：[图片 #{media_id}{desc}]"
        if content and content not in ("[图片]", "[用户发送了一张图片]"):
            summary += f" {content[:200]}"
    else:
        max_len = MAX_QUOTE_FORWARD_CHARS if str(row["msg_type"] or "") == "forward" else 300
        summary = f"{who}：{content[:max_len]}"
    return str(row["event_id"]), summary, media_id, media_path, media_mime


def _can_fold_row(row: dict[str, Any]) -> bool:
    """Only fold consecutive plain-text non-bot messages with no @, command, quote, or media."""
    if row.get("is_bot"):
        return False
    if row.get("media_id") or row.get("refer_summary"):
        return False
    content = str(row.get("content") or "").strip()
    if not content or len(content) > 60:
        return False
    if content.startswith("/") or "@" in content:
        return False
    return True


def _render_single_ambient_line(row: dict[str, Any]) -> str:
    ts_val = float(row.get("source_time") or row.get("created_at") or 0.0)
    ts = datetime.fromtimestamp(ts_val, TZ_CN).strftime("%H:%M") if ts_val > 0 else "--:--"
    name = str(row.get("sender_name") or row.get("sender_id") or "群友")
    if int(row.get("is_bot") or 0) == 1:
        name = f"{name}(我)"
    content = str(row.get("content") or "").strip()
    media_id = str(row.get("media_id") or "")
    media_summary = str(row.get("media_summary") or "").strip()
    refer_summary = str(row.get("refer_summary") or "").strip()

    parts: list[str] = []
    if media_id:
        desc = f": {media_summary}" if media_summary else ""
        parts.append(f"[图片 #{media_id}{desc}]")
        if content and content not in ("[图片]", "[用户发送了一张图片]"):
            parts.append(content)
    elif content:
        parts.append(content)
    if refer_summary:
        parts.append(f"(引用 {refer_summary[:140]})")

    body = " ".join(parts).strip()
    return f"[{ts} {name}] {body}" if body else ""


def fold_ambient_messages_for_view(
    rows: Sequence[dict[str, Any]],
    *,
    max_output: int = 20,
) -> list[str]:
    """Read-time presentation folding: collapse consecutive identical spam while keeping order."""
    lines: list[str] = []
    i = 0
    n = len(rows)
    while i < n:
        row = rows[i]
        if not _can_fold_row(row):
            line = _render_single_ambient_line(row)
            if line:
                lines.append(line)
            i += 1
            continue

        norm = re.sub(r"\s+", "", str(row.get("content") or "").strip()).lower()
        j = i + 1
        while j < n and _can_fold_row(rows[j]):
            cand_norm = re.sub(r"\s+", "", str(rows[j].get("content") or "").strip()).lower()
            if cand_norm != norm:
                break
            j += 1

        group = rows[i:j]
        if len(group) == 1:
            line = _render_single_ambient_line(row)
            if line:
                lines.append(line)
        else:
            ts_val = float(group[-1].get("source_time") or group[-1].get("created_at") or 0.0)
            ts = datetime.fromtimestamp(ts_val, TZ_CN).strftime("%H:%M") if ts_val > 0 else "--:--"
            raw_text = str(row.get("content") or "").strip()
            seen_ids: list[str] = []
            display_names: list[str] = []
            for r in group:
                sid_key = str(r.get("sender_id") or r.get("sender_name") or "群友")
                nm = str(r.get("sender_name") or r.get("sender_id") or "群友")
                if sid_key not in seen_ids:
                    seen_ids.append(sid_key)
                    display_names.append(nm)
            if len(seen_ids) == 1:
                lines.append(f"[{ts} {display_names[0]}] {raw_text} (×{len(group)})")
            else:
                who_str = ", ".join(display_names[:5])
                if len(display_names) > 5:
                    who_str += f" 等{len(display_names)}人"
                suffix = f" (共{len(group)}条)" if len(group) > len(seen_ids) else ""
                lines.append(f"[{ts} {who_str}] {raw_text}{suffix}")
        i = j

    return lines[-max_output:]


def enforce_media_disk_quota(
    media_dir: Path,
    *,
    max_bytes: int = 500 * 1024 * 1024,
    max_age_s: float = 7 * 86400.0,
) -> int:
    """Prune expired or over-quota media files (oldest first). Returns deleted file count."""
    if not media_dir.is_dir():
        return 0
    now = time.time()
    files: list[tuple[float, int, Path]] = []
    deleted = 0
    for p in media_dir.iterdir():
        if not p.is_file():
            continue
        try:
            st = p.stat()
        except OSError:
            continue
        if max_age_s > 0 and (now - st.st_mtime) > max_age_s:
            try:
                p.unlink(missing_ok=True)
                deleted += 1
            except OSError:
                pass
            continue
        files.append((st.st_mtime, st.st_size, p))

    if max_bytes > 0:
        files.sort(key=lambda item: item[0])  # oldest first
        total = sum(sz for _, sz, _ in files)
        for _, sz, p in files:
            if total <= max_bytes:
                break
            try:
                p.unlink(missing_ok=True)
                total -= sz
                deleted += 1
            except OSError:
                pass
    return deleted
