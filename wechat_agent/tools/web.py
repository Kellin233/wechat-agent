"""Per-hop SSRF-safe URL summary (/摘要) and web search (/搜) tools."""

from __future__ import annotations

import base64
import hashlib
import html
import io
import ipaddress
import json
import math
import os
import re
import shutil
import socket
import subprocess
import time
import urllib.parse
import uuid
from pathlib import Path
from typing import Any

import httpx

from wechat_agent.core.tools import ToolContext, ToolRegistry, ToolSpec
from wechat_agent.providers.base import LLMProvider
from wechat_agent.storage.db import Database
from wechat_agent.types import OutboundItem, ToolResult

URL_RE = re.compile(r"https?://[^\s<>'\"）)】，。！？]+", re.IGNORECASE)
MAX_REDIRECTS = 5
_UA = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
)
_MOBILE_UA = (
    "Mozilla/5.0 (Linux; Android 13; Pixel 7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/128.0.0.0 Mobile Safari/537.36"
)


def extract_urls(text: str) -> list[str]:
    if not text:
        return []
    out: list[str] = []
    for u in URL_RE.findall(text):
        clean = u.rstrip(".,;:!?，。；：！？)）]】")
        if clean and clean not in out:
            out.append(clean)
    return out


def validate_public_url(url: str) -> urllib.parse.ParseResult:
    """Validate that `url` uses http/https and resolves ONLY to public IPs."""
    parsed = urllib.parse.urlparse(url.strip())
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError("仅支持公网 http/https 链接")
    host = parsed.hostname
    try:
        infos = socket.getaddrinfo(host, None)
    except OSError as exc:
        raise ValueError(f"域名解析失败：{host}") from exc
    if not infos:
        raise ValueError(f"域名无有效解析记录：{host}")
    for info in infos:
        ip_str = info[4][0]
        try:
            ip = ipaddress.ip_address(ip_str)
        except ValueError as exc:
            raise ValueError(f"非法 IP：{ip_str}") from exc
        if (
            not ip.is_global
            or ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_multicast
            or ip.is_reserved
            or ip.is_unspecified
        ):
            raise ValueError(f"安全限制：拒绝访问内网或保留地址 ({host})")
    return parsed


def _extract_meta_and_spa(raw_html: str) -> tuple[str, str]:
    """Extract og:title/description and Xiaohongshu/Rednote __INITIAL_STATE__ text from SPA HTML."""
    meta_title = ""
    meta_desc = ""
    for m in re.finditer(
        r"<meta[^>]+(?:name|property)=[\"']([^\"']+)[\"'][^>]+content=[\"']([^\"']+)[\"']",
        raw_html,
        re.IGNORECASE,
    ):
        k = m.group(1).strip().lower()
        v = html.unescape(m.group(2)).strip()
        if not v:
            continue
        if k in ("og:title", "twitter:title") and not meta_title:
            meta_title = v
        elif k in ("description", "og:description", "twitter:description") and len(v) > len(meta_desc):
            meta_desc = v

    extra_parts: list[str] = []
    if "__INITIAL_STATE__" in raw_html:
        # Xiaohongshu / Rednote note title, author nickname, and full desc
        tm = re.search(r'"title"\s*:\s*"([^"\\]*(?:\\.[^"\\]*)*)"', raw_html)
        dm = re.search(r'"desc"\s*:\s*"([^"\\]*(?:\\.[^"\\]*)*)"', raw_html)
        nm = re.search(r'"nickname"\s*:\s*"([^"\\]*(?:\\.[^"\\]*)*)"', raw_html)
        imgs = re.findall(r'"urlDefault"\s*:\s*"(https?:[^"]+)"', raw_html)

        def _unescape_js(s: str) -> str:
            return (
                s.replace("\\n", "\n")
                .replace("\\u002F", "/")
                .replace('\\"', '"')
                .replace("\\\\", "\\")
                .strip()
            )

        if tm:
            t_val = _unescape_js(tm.group(1))
            if t_val:
                meta_title = t_val
        if nm:
            author = _unescape_js(nm.group(1))
            if author:
                extra_parts.append(f"作者：{author}")
        if dm:
            d_val = _unescape_js(dm.group(1))
            if d_val:
                extra_parts.append(f"正文：{d_val}")
        if imgs:
            extra_parts.append(f"（该图文笔记包含 {len(imgs)} 张配图）")

    if meta_desc and not any(meta_desc in p for p in extra_parts):
        extra_parts.insert(0, meta_desc)
    return meta_title, "\n".join(extra_parts).strip()


def _strip_html(raw_html: str) -> tuple[str, str]:
    title_m = re.search(r"<title[^>]*>(.*?)</title>", raw_html, re.IGNORECASE | re.S)
    title = html.unescape(re.sub(r"\s+", " ", title_m.group(1))).strip() if title_m else ""
    spa_title, spa_body = _extract_meta_and_spa(raw_html)
    if spa_title and (not title or len(spa_title) < len(title)):
        title = spa_title

    body = re.sub(
        r"<(script|style|noscript|svg|iframe)[^>]*>.*?</\1>",
        " ",
        raw_html,
        flags=re.IGNORECASE | re.S,
    )
    body = re.sub(r"<(br|p|div|li|h[1-6]|tr)[^>]*>", "\n", body, flags=re.IGNORECASE)
    body = re.sub(r"<[^>]+>", " ", body)
    body = html.unescape(body)
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in body.splitlines()]
    lines = [ln for ln in lines if ln]
    plain = "\n".join(lines)
    if spa_body:
        combined = spa_body if len(plain) < 120 or "__INITIAL_STATE__" in raw_html else f"{spa_body}\n\n{plain}"
        return title, combined
    return title, plain


def _fetch_with_per_hop_ssrf_guard(
    url: str,
    *,
    headers: dict[str, str],
    timeout: float = 12.0,
    max_bytes: int = 1_500_000,
) -> tuple[str, str, bytes]:
    """Follow redirects manually, validating EVERY hop BEFORE sending the request."""
    current = url.strip()
    with httpx.Client(follow_redirects=False, timeout=timeout) as client:
        for _ in range(MAX_REDIRECTS + 1):
            validate_public_url(current)
            resp = client.get(current, headers=headers)
            if resp.status_code in (301, 302, 303, 307, 308):
                loc = resp.headers.get("location")
                if not loc:
                    break
                current = urllib.parse.urljoin(current, loc)
                continue
            if resp.status_code >= 400:
                raise ValueError(f"目标页面返回 HTTP {resp.status_code}")
            ctype = (resp.headers.get("content-type") or "").lower()
            return current, ctype, resp.content[:max_bytes]
    raise ValueError("重定向次数过多")


_SKIP_IMG_RE = re.compile(
    r"(favicon|sprite|emoji|avatar|headimg|icon|badge|pixel|beacon|spacer|blank|1x1|\.svg(?:\?|$)|\.ico(?:\?|$))",
    re.I,
)


def extract_html_image_urls(raw_html: str, base_url: str, *, max_images: int = 4) -> list[str]:
    """Extract high-signal article/card image URLs (og:image, twitter:image, WeChat data-src, img src)."""
    candidates: list[str] = []
    # 1. OpenGraph / Twitter Card preview images first
    for pat in (
        r'<meta[^>]+(?:property|name)=["\'](?:og:image|twitter:image)["\'][^>]+content=["\']([^"\']+)["\']',
        r'<meta[^>]+content=["\']([^"\']+)["\'][^>]+(?:property|name)=["\'](?:og:image|twitter:image)["\']',
    ):
        for m in re.finditer(pat, raw_html, re.I):
            candidates.append(html.unescape(m.group(1)).strip())

    # 2. Body images (prefer WeChat MP data-src, then regular src)
    for m in re.finditer(r'<img\b[^>]+?(?:data-src|data-original|src)=["\']([^"\']+)["\']', raw_html, re.I):
        candidates.append(html.unescape(m.group(1)).strip())

    out: list[str] = []
    seen: set[str] = set()
    for raw_u in candidates:
        if not raw_u or raw_u.startswith(("data:", "javascript:", "blob:")):
            continue
        if raw_u.startswith("//"):
            raw_u = "https:" + raw_u
        abs_u = urllib.parse.urljoin(base_url, raw_u)
        if not abs_u.startswith(("http://", "https://")):
            continue
        if _SKIP_IMG_RE.search(abs_u):
            continue
        if abs_u in seen:
            continue
        seen.add(abs_u)
        out.append(abs_u)
        if len(out) >= max_images:
            break
    return out


def fetch_url_text(url: str, *, max_chars: int = 6000, timeout: float = 12.0) -> dict[str, Any]:
    parsed = validate_public_url(url)
    host_l = (parsed.hostname or "").lower()
    ua = (
        _MOBILE_UA
        if any(d in host_l for d in ("xiaohongshu.com", "xhslink.com", "rednote.com", "mp.weixin.qq.com"))
        else _UA
    )
    headers = {
        "User-Agent": ua,
        "Accept": "text/html,application/xhtml+xml,text/plain,application/json;q=0.9,*/*;q=0.8",
        "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
    }

    # Fast path for GitHub repo root URLs
    gh_m = re.match(r"^/([^/]+)/([^/]+)/?$", parsed.path)
    if parsed.hostname and parsed.hostname.lower() in ("github.com", "www.github.com") and gh_m:
        owner, repo = gh_m.group(1), gh_m.group(2).removesuffix(".git")
        try:
            _, _, meta_raw = _fetch_with_per_hop_ssrf_guard(
                f"https://api.github.com/repos/{owner}/{repo}",
                headers={"User-Agent": _UA, "Accept": "application/vnd.github+json"},
                timeout=timeout,
                max_bytes=256_000,
            )
            import json

            meta = json.loads(meta_raw.decode("utf-8", errors="replace"))
            readme = ""
            for branch in (meta.get("default_branch") or "main", "main", "master"):
                for fname in ("README.md", "readme.md", "README_CN.md"):
                    try:
                        _, _, r_raw = _fetch_with_per_hop_ssrf_guard(
                            f"https://raw.githubusercontent.com/{owner}/{repo}/{branch}/{fname}",
                            headers={"User-Agent": _UA},
                            timeout=8.0,
                            max_bytes=120_000,
                        )
                        readme = r_raw.decode("utf-8", errors="replace")
                        if readme:
                            break
                    except Exception:
                        continue
                if readme:
                    break
            summary_src = (
                f"GitHub 仓库：{meta.get('full_name')}\n"
                f"简介：{meta.get('description') or '无'}\n"
                f"语言：{meta.get('language') or '未知'}｜Stars：{meta.get('stargazers_count', 0)}｜Forks：{meta.get('forks_count', 0)}\n"
                f"README 节选：\n{readme[:max_chars]}"
            )
            return {
                "url": url,
                "title": str(meta.get("full_name") or f"{owner}/{repo}"),
                "content": summary_src[:max_chars],
                "image_urls": [],
            }
        except Exception:
            pass

    final_url, ctype, raw = _fetch_with_per_hop_ssrf_guard(url, headers=headers, timeout=timeout)
    charset = "utf-8"
    cm = re.search(r"charset=([a-zA-Z0-9_-]+)", ctype)
    if cm:
        charset = cm.group(1)
    decoded = raw.decode(charset, errors="replace")
    image_urls: list[str] = []
    if "html" in ctype or "<html" in decoded[:500].lower():
        title, content = _strip_html(decoded)
        image_urls = extract_html_image_urls(decoded, final_url, max_images=4)
    else:
        title, content = "", decoded.strip()
    if not content and not image_urls:
        raise ValueError("网页正文为空或需要登录才能查看")
    return {
        "url": final_url,
        "title": title[:200],
        "content": content[:max_chars],
        "image_urls": image_urls,
    }


def _build_url_vision_images(
    image_urls: list[str],
    *,
    referer: str,
    media_dir: Path | None = None,
) -> list[str]:
    """Download up to 4 page images (SSRF-guarded) and return base64 JPEG/PNG data URLs for Vision."""
    raw_imgs: list[bytes] = []
    for u in image_urls[:4]:
        raw = _download_image_bytes(u, referer=referer, timeout=10.0)
        if raw and len(raw) >= 4096:
            raw_imgs.append(raw)
    if not raw_imgs:
        return []
    if len(raw_imgs) > 1 and media_dir is not None:
        try:
            sheets = _stitch_images_to_sheets(raw_imgs, media_dir, prefix="urlimg", per_sheet=4)
            if sheets:
                return [f"data:image/jpeg;base64,{base64.b64encode(sheets[0].read_bytes()).decode('ascii')}"]
        except Exception:
            pass
    data_urls: list[str] = []
    for raw in raw_imgs[:2]:
        mime = "image/png" if raw[:4] == b"\x89PNG" else "image/jpeg"
        data_urls.append(f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}")
    return data_urls


def summarize_url(
    provider: LLMProvider,
    url: str,
    *,
    fallback_text: str = "",
    media_dir: Path | None = None,
    allow_fallback_only: bool = True,
) -> str:
    try:
        page = fetch_url_text(url)
    except Exception:
        if not allow_fallback_only:
            return ""
        if not fallback_text.strip():
            raise
        page = {"url": url, "title": "", "content": fallback_text.strip()[:2000], "image_urls": []}

    img_data_urls = _build_url_vision_images(
        list(page.get("image_urls") or ()),
        referer=str(page.get("url") or url),
        media_dir=media_dir,
    )
    text_block = f"标题：{page['title'] or '无'}\n链接：{page['url']}\n正文：\n{page['content'] or '（正文极少，请重点看附带配图）'}"
    if img_data_urls:
        user_content: Any = [{"type": "text", "text": text_block}] + [
            {"type": "image_url", "image_url": {"url": u}} for u in img_data_urls
        ]
    else:
        user_content = text_block

    resp = provider.chat(
        instructions=(
            "你是多模态网页/帖子速读助手。请结合正文与附带配图（如有）总结为清晰简练的中文："
            "1) 一句话定位；2) 2-4条核心要点（务必读出配图里的关键文字、截图或画面信息，绝不编造）。"
            "总字数控制在 260 字以内。"
        ),
        messages=[{"role": "user", "content": user_content}],
        tools=(),
        timeout_s=35.0,
    )
    title_line = f"🔗 {page['title']}\n" if page["title"] else f"🔗 {page['url']}\n"
    img_note = "（已读图文）\n" if img_data_urls else ""
    return title_line + img_note + (resp.content.strip() or "摘要生成为空。")


# ---------------------------------------------------------------------------
# Rich Media Share Parsers (Mode A: Original Content + Stitched HD Images)
# + On-Demand Multimodal Summarizer (Mode B: `summarize_recent_share` tool)
# ---------------------------------------------------------------------------


def _fmt_count(val: Any) -> str:
    s = str(val or "").strip()
    if not s:
        return "0"
    if s.isdigit():
        n = int(s)
        if n >= 10000:
            return f"{n / 10000:.1f}万"
        return str(n)
    return s


def _download_video_to_file(
    url: str,
    media_dir: Path,
    *,
    prefix: str = "vid",
    referer: str = "",
    max_bytes: int = 100 * 1024 * 1024,
    timeout: float = 40.0,
) -> tuple[Path | None, str]:
    """Stream-download a public MP4 video with per-hop SSRF guard and strict byte limit.

    Returns `(saved_path, error_code)` where `error_code` is "" on success,
    `"too_large"` when exceeding `max_bytes`, or `"download_failed"` otherwise.
    """
    if max_bytes <= 0 or not url:
        return None, "disabled"
    headers = {"User-Agent": _UA, "Accept": "video/mp4,video/*;q=0.9,*/*;q=0.5"}
    if referer:
        headers["Referer"] = referer

    current = url.strip()
    media_dir.mkdir(parents=True, exist_ok=True)
    ts = int(time.time())
    uid = uuid.uuid4().hex[:8]
    out_path = media_dir / f"{prefix}_{ts}_{uid}.mp4"
    tmp_path = out_path.with_suffix(".mp4.tmp")

    try:
        with httpx.Client(follow_redirects=False, timeout=httpx.Timeout(timeout, connect=12.0)) as client:
            for _ in range(MAX_REDIRECTS + 1):
                validate_public_url(current)
                with client.stream("GET", current, headers=headers) as resp:
                    if resp.status_code in (301, 302, 303, 307, 308):
                        loc = resp.headers.get("location")
                        if not loc:
                            return None, "download_failed"
                        current = urllib.parse.urljoin(current, loc)
                        continue
                    if resp.status_code >= 400:
                        return None, f"http_{resp.status_code}"
                    ctype = (resp.headers.get("content-type") or "").lower()
                    if ctype and any(bad in ctype for bad in ("text/html", "application/json", "text/plain")):
                        return None, "not_video"
                    raw_cl = resp.headers.get("content-length") or ""
                    if raw_cl.isdigit() and int(raw_cl) > max_bytes:
                        return None, "too_large"

                    written = 0
                    with tmp_path.open("wb") as fh:
                        for chunk in resp.iter_bytes(chunk_size=65536):
                            if not chunk:
                                continue
                            written += len(chunk)
                            if written > max_bytes:
                                fh.close()
                                tmp_path.unlink(missing_ok=True)
                                return None, "too_large"
                            fh.write(chunk)
                    if written < 8 * 1024:
                        tmp_path.unlink(missing_ok=True)
                        return None, "too_small"
                    tmp_path.replace(out_path)
                    return out_path, ""
        return None, "too_many_redirects"
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        return None, "download_failed"


def _probe_video_meta(path: Path) -> tuple[float, int, int, str]:
    """Return (duration_s, width, height, video_codec_lower) via ffprobe, or zeros on failure."""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe or not path.is_file():
        return 0.0, 0, 0, ""
    try:
        proc = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-print_format",
                "json",
                "-show_format",
                "-show_streams",
                str(path),
            ],
            capture_output=True,
            text=True,
            timeout=12.0,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return 0.0, 0, 0, ""
        info = json.loads(proc.stdout)
        fmt = info.get("format") or {}
        dur = 0.0
        try:
            dur = float(fmt.get("duration") or 0.0)
        except (TypeError, ValueError):
            dur = 0.0
        width, height, vcodec = 0, 0, ""
        for st in info.get("streams") or ():
            if isinstance(st, dict) and st.get("codec_type") == "video":
                width = int(st.get("width") or 0)
                height = int(st.get("height") or 0)
                vcodec = str(st.get("codec_name") or "").strip().lower()
                if dur <= 0.0:
                    try:
                        dur = float(st.get("duration") or 0.0)
                    except (TypeError, ValueError):
                        pass
                break
        return max(0.0, dur), width, height, vcodec
    except Exception:
        return 0.0, 0, 0, ""


def _compress_video_for_wechat(
    src_path: Path,
    *,
    target_bytes: int = 23 * 1024 * 1024,
    timeout_s: float = 150.0,
) -> tuple[Path, int, int]:
    """Adaptively transcode oversized or non-H.264 MP4 videos into crisp WeChat-friendly H.264/AAC MP4.

    Videos already <= target_bytes and H.264 pass through untouched (0 quality loss).
    Returns (final_path, orig_bytes, final_bytes).
    """
    if not src_path.is_file():
        return src_path, 0, 0
    orig_size = src_path.stat().st_size
    if target_bytes <= 0 or orig_size <= 0:
        return src_path, orig_size, orig_size

    duration, _w, _h, vcodec = _probe_video_meta(src_path)
    needs_size_shrink = orig_size > target_bytes
    needs_codec_fix = bool(vcodec) and vcodec not in ("h264", "avc1")
    if not needs_size_shrink and not needs_codec_fix:
        return src_path, orig_size, orig_size

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        return src_path, orig_size, orig_size

    out_path = src_path.with_name(src_path.stem + "_cmp.mp4")
    try:
        cmd: list[str] = [
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(src_path),
        ]
        if needs_size_shrink and duration > 0.5:
            # Leave ~10% headroom for MP4 muxing overhead + VBR peaks so final size lands safely under target_bytes.
            budget_bits = int(target_bytes * 0.90 * 8)
            total_bps = budget_bits / duration
            if total_bps >= 500_000:
                audio_bps = 96_000
            elif total_bps >= 250_000:
                audio_bps = 64_000
            else:
                audio_bps = 48_000
            video_bps = max(140_000, int(total_bps - audio_bps))
            if video_bps >= 1_100_000:
                max_side = 1280
            elif video_bps >= 500_000:
                max_side = 960
            elif video_bps >= 250_000:
                max_side = 720
            else:
                max_side = 640
            vf = (
                f"scale=w='min(iw,{max_side})':h='min(ih,{max_side})':force_original_aspect_ratio=decrease,"
                "scale=trunc(iw/2)*2:trunc(ih/2)*2"
            )
            cmd.extend(
                [
                    "-vf",
                    vf,
                    "-c:v",
                    "libx264",
                    "-preset",
                    "veryfast",
                    "-profile:v",
                    "main",
                    "-pix_fmt",
                    "yuv420p",
                    "-b:v",
                    str(video_bps),
                    "-maxrate",
                    str(int(video_bps * 1.25)),
                    "-bufsize",
                    str(int(video_bps * 2.0)),
                    "-c:a",
                    "aac",
                    "-b:a",
                    f"{audio_bps // 1000}k",
                    "-ac",
                    "2",
                    "-movflags",
                    "+faststart",
                    str(out_path),
                ]
            )
        else:
            # Either duration unavailable or small non-H.264 clip: CRF 24-28 with 720p cap
            crf = "28" if needs_size_shrink else "23"
            vf = (
                "scale=w='min(iw,1280)':h='min(ih,1280)':force_original_aspect_ratio=decrease,"
                "scale=trunc(iw/2)*2:trunc(ih/2)*2"
            )
            cmd.extend(
                [
                    "-vf",
                    vf,
                    "-c:v",
                    "libx264",
                    "-preset",
                    "veryfast",
                    "-profile:v",
                    "main",
                    "-pix_fmt",
                    "yuv420p",
                    "-crf",
                    crf,
                    "-c:a",
                    "aac",
                    "-b:a",
                    "96k",
                    "-ac",
                    "2",
                    "-movflags",
                    "+faststart",
                    str(out_path),
                ]
            )

        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
        if proc.returncode == 0 and out_path.is_file():
            out_size = out_path.stat().st_size
            if out_size >= 8 * 1024 and (
                (needs_size_shrink and out_size < orig_size)
                or (not needs_size_shrink and out_size <= target_bytes)
            ):
                out_path.replace(src_path)
                return src_path, orig_size, out_size
        out_path.unlink(missing_ok=True)
    except Exception:
        try:
            out_path.unlink(missing_ok=True)
        except OSError:
            pass
    return src_path, orig_size, orig_size


def _download_image_bytes(url: str, *, referer: str = "", timeout: float = 12.0) -> bytes | None:
    try:
        headers = {"User-Agent": _MOBILE_UA}
        if referer:
            headers["Referer"] = referer
        _, ctype, raw = _fetch_with_per_hop_ssrf_guard(
            url, headers=headers, timeout=timeout, max_bytes=6_000_000
        )
        if raw and ("image" in ctype or raw[:4] in (b"\xff\xd8\xff\xe0", b"\xff\xd8\xff\xe1", b"\x89PNG", b"RIFF")):
            return raw
    except Exception:
        return None
    return None


def _stitch_images_to_sheets(
    raw_images: list[bytes],
    output_dir: Path,
    *,
    prefix: str = "share",
    per_sheet: int = 6,
) -> list[Path]:
    """Save 1 image directly, or stitch multiple images into crisp 2-column HD JPEG sheets."""
    from PIL import Image

    output_dir.mkdir(parents=True, exist_ok=True)
    loaded: list[Image.Image] = []
    for raw in raw_images:
        try:
            im = Image.open(io.BytesIO(raw))
            im.load()
            if im.mode != "RGB":
                im = im.convert("RGB")
            loaded.append(im)
        except Exception:
            continue

    if not loaded:
        return []

    stamp = hashlib.sha256(f"{time.time_ns()}:{len(loaded)}".encode("ascii")).hexdigest()[:10]
    saved_paths: list[Path] = []

    # Single image: save directly at clean HD width
    if len(loaded) == 1:
        im = loaded[0]
        if max(im.size) > 1600:
            im.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
        out = output_dir / f"{prefix}_{stamp}_1.jpg"
        im.save(out, format="JPEG", quality=88, optimize=True)
        return [out]

    # Multi-image: 2-column crisp grid sheets (up to `per_sheet` panels per sheet)
    col_w = 720
    pad = 14
    for s_idx in range(0, len(loaded), per_sheet):
        chunk = loaded[s_idx : s_idx + per_sheet]
        resized: list[Image.Image] = []
        for im in chunk:
            scale = col_w / max(1, im.width)
            new_h = max(120, min(1400, int(im.height * scale)))
            resized.append(im.resize((col_w, new_h), Image.Resampling.LANCZOS))

        cols = 2 if len(resized) >= 2 else 1
        rows = math.ceil(len(resized) / cols)
        row_heights: list[int] = []
        for r in range(rows):
            row_imgs = resized[r * cols : (r + 1) * cols]
            row_heights.append(max(im.height for im in row_imgs))

        canvas_w = cols * col_w + (cols + 1) * pad
        canvas_h = sum(row_heights) + (rows + 1) * pad
        canvas = Image.new("RGB", (canvas_w, canvas_h), (248, 248, 248))

        y = pad
        for r in range(rows):
            row_imgs = resized[r * cols : (r + 1) * cols]
            rh = row_heights[r]
            for c_i, im in enumerate(row_imgs):
                x = pad + c_i * (col_w + pad)
                canvas.paste(im, (x, y + (rh - im.height) // 2))
            y += rh + pad

        out = output_dir / f"{prefix}_{stamp}_{s_idx // per_sheet + 1}.jpg"
        canvas.save(out, format="JPEG", quality=86, optimize=True)
        saved_paths.append(out)

    return saved_paths


def _save_original_images(
    raw_images: list[bytes],
    output_dir: Path,
    *,
    prefix: str = "img",
    max_side: int = 1920,
) -> list[Path]:
    """Save each downloaded image individually as an RGB JPEG (or raw fallback) without stitching."""
    if not raw_images:
        return []
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = f"{int(time.time())}_{uuid.uuid4().hex[:6]}"
    saved: list[Path] = []
    try:
        from PIL import Image, ImageOps  # type: ignore
    except Exception:
        Image = None  # type: ignore
        ImageOps = None  # type: ignore

    for idx, raw in enumerate(raw_images, start=1):
        if not raw:
            continue
        out = output_dir / f"{prefix}_{stamp}_{idx}.jpg"
        if Image is not None:
            try:
                im = Image.open(io.BytesIO(raw))
                if ImageOps is not None:
                    im = ImageOps.exif_transpose(im)
                if im.mode in ("RGBA", "LA", "P"):
                    bg = Image.new("RGB", im.size, (255, 255, 255))
                    rgba = im.convert("RGBA")
                    bg.paste(rgba, mask=rgba.split()[-1])
                    im = bg
                elif im.mode != "RGB":
                    im = im.convert("RGB")
                if max(im.size) > max_side:
                    im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
                im.save(out, format="JPEG", quality=90, optimize=True)
                saved.append(out)
                continue
            except Exception:
                pass
        # Fallback if Pillow unavailable or decode failed on valid raw JPEG/PNG bytes
        if raw.startswith(b"\x89PNG"):
            out = output_dir / f"{prefix}_{stamp}_{idx}.png"
        out.write_bytes(raw)
        saved.append(out)
    return saved


def parse_xiaohongshu_rich(
    url: str,
    media_dir: Path,
    *,
    max_video_bytes: int = 100 * 1024 * 1024,
    video_target_bytes: int = 23 * 1024 * 1024,
) -> tuple[str, tuple[OutboundItem, ...], dict[str, Any]] | None:
    """Parse Xiaohongshu / Rednote post into Mode A original text + individual original images."""
    headers = {
        "User-Agent": _MOBILE_UA,
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
    }
    final_url, _, raw = _fetch_with_per_hop_ssrf_guard(url, headers=headers, timeout=14.0, max_bytes=2_500_000)
    decoded = raw.decode("utf-8", errors="replace")
    m = re.search(r"window\.__INITIAL_STATE__\s*=\s*(\{.*?\})\s*</script>", decoded, re.S)
    if not m:
        return None
    try:
        state = json.loads(m.group(1).replace(":undefined", ":null"))
    except Exception:
        return None

    note = (state.get("noteData") or {}).get("data", {}).get("noteData") or {}
    if not note:
        for _, v in ((state.get("note") or {}).get("noteDetailMap") or {}).items():
            if isinstance(v, dict) and v.get("note"):
                note = v["note"]
                break
    if not note:
        return None

    title = str(note.get("title") or "").strip()
    desc = str(note.get("desc") or "").replace("[话题]#", "").strip()
    user = note.get("user") or {}
    author = str(user.get("nickName") or user.get("nickname") or "小红书作者").strip()
    interact = note.get("interactInfo") or {}
    likes = _fmt_count(interact.get("likedCount"))
    collects = _fmt_count(interact.get("collectedCount"))
    comments = _fmt_count(interact.get("commentCount"))
    note_type = str(note.get("type") or "normal")

    img_urls: list[str] = []
    for item in note.get("imageList") or ():
        if not isinstance(item, dict):
            continue
        u = str(item.get("url") or item.get("urlDefault") or "").strip()
        if not u:
            info_list = item.get("infoList") or ()
            if info_list and isinstance(info_list[-1], dict):
                u = str(info_list[-1].get("url") or "").strip()
        if u and u not in img_urls:
            img_urls.append(u)

    video_urls: list[str] = []
    if note_type == "video":
        vid = note.get("video") or {}
        media_obj = vid.get("media") or {}
        stream_obj = media_obj.get("stream") or {}
        for codec in ("h264", "h265"):
            for st in (stream_obj.get(codec) or ()):
                if not isinstance(st, dict):
                    continue
                for cand in (st.get("masterUrl"), *(st.get("backupUrls") or ())):
                    u = str(cand or "").strip()
                    if u and u not in video_urls:
                        video_urls.append(u)
    video_url = video_urls[0] if video_urls else ""

    video_path: Path | None = None
    video_orig_bytes = 0
    video_final_bytes = 0
    video_note = ""
    if video_urls and max_video_bytes > 0:
        last_err = ""
        for vu in video_urls[:3]:
            vp, verr = _download_video_to_file(
                vu,
                media_dir,
                prefix="xhsvid",
                referer="https://www.xiaohongshu.com/",
                max_bytes=max_video_bytes,
            )
            if vp is not None:
                video_path, video_orig_bytes, video_final_bytes = _compress_video_for_wechat(
                    vp, target_bytes=video_target_bytes
                )
                break
            last_err = verr
        if video_path is None:
            mb_lim = max(1, max_video_bytes // (1024 * 1024))
            if last_err == "too_large":
                video_note = f"🎬 视频超过 {mb_lim}MB 上限，暂未附带原视频，可点上方直链观看"
            else:
                video_note = "🎬 视频下载受限，已保留直链"

    raw_imgs: list[bytes] = []
    # For single-cover video notes where we successfully downloaded the MP4, skip redundant cover image
    if not (video_path is not None and len(img_urls) <= 1):
        for u in img_urls[:12]:
            b = _download_image_bytes(u, referer="https://www.xiaohongshu.com/")
            if b:
                raw_imgs.append(b)

    img_paths = _save_original_images(raw_imgs, media_dir, prefix="xhs") if raw_imgs else []
    outbound_list: list[OutboundItem] = [
        OutboundItem(kind="image", text="", media_url=f"/wechat/agent/media/{p.name}", media_file=p.name)
        for p in img_paths
    ]
    if video_path is not None:
        outbound_list.append(
            OutboundItem(
                kind="video",
                text="",
                media_url=f"/wechat/agent/media/{video_path.name}",
                media_file=video_path.name,
            )
        )
    outbound_media = tuple(outbound_list)

    lines = [f"📕 小红书 · {author}（👍{likes} ｜ ⭐{collects} ｜ 💬{comments}）"]
    if title:
        lines.append(f"标题：{title}")
    if desc:
        lines.append(desc[:1000])
    if video_path is not None:
        sz_mb = (video_final_bytes or video_path.stat().st_size) / (1024 * 1024)
        if video_orig_bytes > video_final_bytes > 0 and (video_orig_bytes - video_final_bytes) >= 512 * 1024:
            orig_mb = video_orig_bytes / (1024 * 1024)
            lines.append(f"🎬 已附带视频（原 {orig_mb:.1f}MB → 压后 {sz_mb:.1f}MB）")
        else:
            lines.append(f"🎬 已附带原视频（{sz_mb:.1f}MB）")
    elif video_url:
        lines.append(f"🎬 视频直链：{video_url}")
        if video_note:
            lines.append(video_note)
    if img_paths:
        if len(img_urls) > len(img_paths):
            extra_note = f"已发出前 {len(img_paths)} 张原图"
        else:
            extra_note = f"已发出全部 {len(img_paths)} 张原图"
        lines.append(f"🖼️ 共 {len(img_urls)} 张配图（{extra_note}；想看文字要点可直接说「可莉总结一下刚才那篇小红书」）")
    text = "\n".join(lines)

    cache_record = {
        "platform": "xiaohongshu",
        "title": title or desc[:60],
        "author": author,
        "url": final_url,
        "text": text,
        "image_paths": [str(p) for p in img_paths],
        "ts": time.time(),
    }
    return text, outbound_media, cache_record


def parse_bilibili_rich(
    url: str,
    media_dir: Path,
    *,
    max_video_bytes: int = 100 * 1024 * 1024,
    video_target_bytes: int = 23 * 1024 * 1024,
    max_duration_s: int = 300,
) -> tuple[str, tuple[OutboundItem, ...], dict[str, Any]] | None:
    """Parse Bilibili video link (bilibili.com / b23.tv) into metadata + short MP4 video (or cover image)."""
    resolved = url
    if "b23.tv" in url.lower():
        resolved, _, _ = _fetch_with_per_hop_ssrf_guard(
            url, headers={"User-Agent": _UA}, timeout=10.0, max_bytes=64_000
        )
    bm = re.search(r"(BV[0-9A-Za-z]{10})", resolved)
    if not bm:
        return None
    bvid = bm.group(1)
    _, _, api_raw = _fetch_with_per_hop_ssrf_guard(
        f"https://api.bilibili.com/x/web-interface/view?bvid={bvid}",
        headers={"User-Agent": _UA, "Referer": "https://www.bilibili.com/"},
        timeout=10.0,
        max_bytes=256_000,
    )
    payload = json.loads(api_raw.decode("utf-8", errors="replace"))
    data = payload.get("data") or {}
    if not data:
        return None

    title = str(data.get("title") or "").strip()
    desc = str(data.get("desc") or "").strip()
    author = str((data.get("owner") or {}).get("name") or "UP主").strip()
    stat = data.get("stat") or {}
    pic = str(data.get("pic") or "").strip()
    cid = int(data.get("cid") or 0)
    dur = int(data.get("duration") or 0)
    dur_str = f"{dur // 60}:{dur % 60:02d}" if dur > 0 else ""

    video_path: Path | None = None
    video_orig_bytes = 0
    video_final_bytes = 0
    video_note = ""
    if cid > 0 and max_video_bytes > 0 and (max_duration_s <= 0 or (0 < dur <= max_duration_s)):
        for qn in (64, 32):
            try:
                _, _, play_raw = _fetch_with_per_hop_ssrf_guard(
                    f"https://api.bilibili.com/x/player/playurl?bvid={bvid}&cid={cid}&qn={qn}&fnval=1&platform=html5&high_quality=1",
                    headers={"User-Agent": _UA, "Referer": "https://www.bilibili.com/"},
                    timeout=10.0,
                    max_bytes=256_000,
                )
                play_data = (json.loads(play_raw.decode("utf-8", errors="replace")).get("data") or {})
                durl = play_data.get("durl") or []
                if not durl or not isinstance(durl[0], dict):
                    continue
                vsize = int(durl[0].get("size") or 0)
                if vsize > max_video_bytes:
                    video_note = f"🎬 视频体积超限（>{max(1, max_video_bytes // (1024 * 1024))}MB），已发封面与链接"
                    continue
                vurl = str(durl[0].get("url") or "").strip()
                if not vurl:
                    continue
                vp, verr = _download_video_to_file(
                    vurl,
                    media_dir,
                    prefix="bilivid",
                    referer="https://www.bilibili.com/",
                    max_bytes=max_video_bytes,
                )
                if vp is not None:
                    video_path, video_orig_bytes, video_final_bytes = _compress_video_for_wechat(
                        vp, target_bytes=video_target_bytes
                    )
                    video_note = ""
                    break
                if verr == "too_large":
                    video_note = f"🎬 视频体积超限（>{max(1, max_video_bytes // (1024 * 1024))}MB），已发封面与链接"
            except Exception:
                continue
    elif dur > max_duration_s > 0:
        video_note = f"🎬 视频较长（{dur_str}），已发封面与原链接"

    sheet_paths: list[Path] = []
    if pic and video_path is None:
        b = _download_image_bytes(pic, referer="https://www.bilibili.com/")
        if b:
            sheet_paths = _save_original_images([b], media_dir, prefix="bili")

    outbound_list: list[OutboundItem] = [
        OutboundItem(kind="image", text="", media_url=f"/wechat/agent/media/{p.name}", media_file=p.name)
        for p in sheet_paths
    ]
    if video_path is not None:
        outbound_list.append(
            OutboundItem(
                kind="video",
                text="",
                media_url=f"/wechat/agent/media/{video_path.name}",
                media_file=video_path.name,
            )
        )
    outbound_media = tuple(outbound_list)
    lines = [
        f"📺 B站 · UP主「{author}」" + (f"（时长 {dur_str}）" if dur_str else ""),
        f"标题：{title}",
        f"▶ {_fmt_count(stat.get('view'))} ｜ 👍 {_fmt_count(stat.get('like'))} ｜ 🪙 {_fmt_count(stat.get('coin'))} ｜ ⭐ {_fmt_count(stat.get('favorite'))}",
    ]
    if desc and desc != "-":
        lines.append(f"简介：{desc[:500]}")
    if video_path is not None:
        sz_mb = (video_final_bytes or video_path.stat().st_size) / (1024 * 1024)
        if video_orig_bytes > video_final_bytes > 0 and (video_orig_bytes - video_final_bytes) >= 512 * 1024:
            orig_mb = video_orig_bytes / (1024 * 1024)
            lines.append(f"🎬 已附带视频（原 {orig_mb:.1f}MB → 压后 {sz_mb:.1f}MB）")
        else:
            lines.append(f"🎬 已附带视频（{sz_mb:.1f}MB）")
    elif video_note:
        lines.append(video_note)
    lines.append(f"🔗 https://www.bilibili.com/video/{bvid}")
    text = "\n".join(lines)

    cache_record = {
        "platform": "bilibili",
        "title": title,
        "author": author,
        "url": f"https://www.bilibili.com/video/{bvid}",
        "text": text,
        "image_paths": [str(p) for p in sheet_paths],
        "ts": time.time(),
    }
    return text, outbound_media, cache_record


def save_last_share(db: Database, scope_id: str, record: dict[str, Any]) -> None:
    with db.transaction() as conn:
        conn.execute(
            """
            INSERT INTO kv_state (key, value, updated_at) VALUES (?, ?, ?)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at
            """,
            (f"last_share:{scope_id}", json.dumps(record, ensure_ascii=False), time.time()),
        )


def load_last_share(db: Database, scope_id: str) -> dict[str, Any] | None:
    with db.read() as conn:
        row = conn.execute(
            "SELECT value FROM kv_state WHERE key = ?", (f"last_share:{scope_id}",)
        ).fetchone()
    if row is None:
        return None
    try:
        return json.loads(str(row["value"]))
    except Exception:
        return None


def _extract_twitter_video_candidates(video_obj: dict[str, Any]) -> list[str]:
    """Return MP4 URLs from an FxTwitter video object ordered highest bitrate -> lowest."""
    scored: list[tuple[int, str]] = []
    seen: set[str] = set()
    for fmt in (video_obj.get("formats") or ()):
        if not isinstance(fmt, dict):
            continue
        u = str(fmt.get("url") or "").strip()
        container = str(fmt.get("container") or "").lower()
        if not u or u in seen:
            continue
        if container and container != "mp4" and ".mp4" not in u.lower():
            continue
        if ".m3u8" in u.lower():
            continue
        br = int(fmt.get("bitrate") or 0)
        scored.append((br, u))
        seen.add(u)
    scored.sort(key=lambda x: x[0], reverse=True)
    out = [u for _, u in scored]
    primary = str(video_obj.get("url") or "").strip()
    if primary and primary not in seen and ".m3u8" not in primary.lower():
        out.insert(0, primary)
    return out


def parse_twitter_rich(
    url: str,
    media_dir: Path,
    *,
    max_video_bytes: int = 100 * 1024 * 1024,
    video_target_bytes: int = 23 * 1024 * 1024,
) -> tuple[str, tuple[OutboundItem, ...], dict[str, Any]] | None:
    """Parse X/Twitter status via public FxTwitter JSON API -> full text + original images & MP4 videos."""
    parsed = urllib.parse.urlparse(url)
    m = re.search(r"/([^/]+)/status/(\d+)", parsed.path or "")
    if not m:
        return None
    user_handle, status_id = m.group(1), m.group(2)
    api_url = f"https://api.fxtwitter.com/{user_handle}/status/{status_id}"
    try:
        _, _, raw = _fetch_with_per_hop_ssrf_guard(
            api_url,
            headers={"User-Agent": _UA, "Accept": "application/json"},
            timeout=15.0,
            max_bytes=512_000,
        )
        data = json.loads(raw.decode("utf-8", errors="replace"))
    except Exception:
        return None
    tweet = data.get("tweet") if isinstance(data, dict) else None
    if not isinstance(tweet, dict):
        return None

    author_obj = tweet.get("author") or {}
    author = str(author_obj.get("name") or author_obj.get("screen_name") or user_handle)
    body = str(tweet.get("text") or "").strip()
    quote = tweet.get("quote") if isinstance(tweet.get("quote"), dict) else None
    if quote and quote.get("text"):
        q_author = str((quote.get("author") or {}).get("name") or "引用")
        body = f"{body}\n\n[引用 @{q_author}]：{str(quote.get('text') or '').strip()}".strip()

    img_urls: list[str] = []
    video_objs: list[dict[str, Any]] = []
    for container in (tweet, quote):
        if not isinstance(container, dict):
            continue
        media = container.get("media") or {}
        for ph in (media.get("photos") or ()):
            u = str(ph.get("url") or "").strip()
            if u and u not in img_urls:
                img_urls.append(u)
        for vd in (media.get("videos") or ()):
            if isinstance(vd, dict):
                video_objs.append(vd)

    video_paths: list[Path] = []
    video_notes: list[str] = []
    for vd in video_objs[:2]:
        cands = _extract_twitter_video_candidates(vd)
        downloaded: Path | None = None
        last_err = ""
        if cands and max_video_bytes > 0:
            for vu in cands[:4]:
                vp, verr = _download_video_to_file(
                    vu,
                    media_dir,
                    prefix="xvid",
                    referer="https://x.com/",
                    max_bytes=max_video_bytes,
                )
                if vp is not None:
                    downloaded, _, _ = _compress_video_for_wechat(vp, target_bytes=video_target_bytes)
                    break
                last_err = verr
                if verr not in ("too_large", "download_failed") and not verr.startswith("http_"):
                    break
        if downloaded is not None:
            video_paths.append(downloaded)
        else:
            thumb = str(vd.get("thumbnail_url") or "").strip()
            if thumb and thumb not in img_urls:
                img_urls.append(thumb)
            if last_err == "too_large":
                mb_lim = max(1, max_video_bytes // (1024 * 1024))
                video_notes.append(f"🎬 视频超过 {mb_lim}MB 上限，已发封面图（可点原链接观看）")
            elif cands:
                video_notes.append("🎬 视频暂无法下载，已发封面图")

    raw_imgs: list[bytes] = []
    for u in img_urls[:6]:
        b = _download_image_bytes(u, referer="https://x.com/", timeout=12.0)
        if b:
            raw_imgs.append(b)

    img_paths = _save_original_images(raw_imgs, media_dir, prefix="xpost") if raw_imgs else []
    outbound_list: list[OutboundItem] = [
        OutboundItem(kind="image", media_url=f"/wechat/agent/media/{p.name}", media_file=p.name)
        for p in img_paths
    ]
    for vp in video_paths:
        outbound_list.append(
            OutboundItem(kind="video", media_url=f"/wechat/agent/media/{vp.name}", media_file=vp.name)
        )
    outbound_media = tuple(outbound_list)

    stats = (
        f"❤️ {_fmt_count(tweet.get('likes'))}  "
        f"🔁 {_fmt_count(tweet.get('retweets'))}  "
        f"💬 {_fmt_count(tweet.get('replies'))}"
    )
    meta_lines = [f"🐦 X/Twitter | {author}", body or "（纯图/视频推文）", stats]
    if img_paths:
        meta_lines.append(f"🖼️ 已发出 {len(img_paths)} 张推文原图")
    if video_paths:
        total_mb = sum(vp.stat().st_size for vp in video_paths) / (1024 * 1024)
        meta_lines.append(f"🎬 已附带 {len(video_paths)} 段推文视频（共 {total_mb:.1f}MB）")
    elif video_notes:
        meta_lines.append(video_notes[0])
    meta_text = "\n".join(meta_lines)
    cache_rec = {
        "platform": "x",
        "url": url,
        "title": f"X推文 - {author}",
        "text": meta_text,
        "image_paths": [str(p) for p in img_paths],
        "saved_at": time.time(),
    }
    return meta_text, outbound_media, cache_rec


def build_auto_url_reply(
    *,
    provider: LLMProvider,
    url: str,
    media_dir: Path,
    fallback_text: str = "",
    max_video_bytes: int = 100 * 1024 * 1024,
    video_target_bytes: int = 23 * 1024 * 1024,
    bilibili_max_duration_s: int = 300,
) -> tuple[str, tuple[OutboundItem, ...], dict[str, Any] | None]:
    """Mode A for rich social links (Xiaohongshu/Bilibili/X: original text + HD images + MP4 videos);
    multimodal `summarize_url` for general web pages & GitHub repos; silent skip on anti-crawl walls."""
    host = (urllib.parse.urlparse(url).hostname or "").lower()
    if any(d in host for d in ("xiaohongshu.com", "xhslink.com", "rednote.com")):
        res = parse_xiaohongshu_rich(
            url,
            media_dir,
            max_video_bytes=max_video_bytes,
            video_target_bytes=video_target_bytes,
        )
        if res is not None:
            return res
    elif any(d in host for d in ("bilibili.com", "b23.tv")):
        res = parse_bilibili_rich(
            url,
            media_dir,
            max_video_bytes=max_video_bytes,
            video_target_bytes=video_target_bytes,
            max_duration_s=bilibili_max_duration_s,
        )
        if res is not None:
            return res
    elif any(d in host for d in ("x.com", "twitter.com")):
        res = parse_twitter_rich(
            url,
            media_dir,
            max_video_bytes=max_video_bytes,
            video_target_bytes=video_target_bytes,
        )
        if res is not None:
            return res

    # Never parrot the user's own message caption when an e-commerce/login-walled link fails to fetch!
    summary = summarize_url(
        provider,
        url,
        fallback_text=fallback_text,
        media_dir=media_dir,
        allow_fallback_only=False,
    )
    return summary, (), None


def _search_web_snippets(query: str, *, max_results: int = 5) -> list[dict[str, str]]:
    """Search via Tavily (if `TAVILY_API_KEY` is set) or DuckDuckGo HTML fallback."""
    tavily_key = os.getenv("TAVILY_API_KEY", "").strip()
    if tavily_key:
        with httpx.Client(timeout=12.0) as client:
            r = client.post(
                "https://api.tavily.com/search",
                json={"api_key": tavily_key, "query": query, "max_results": max_results},
            )
            if r.status_code == 200:
                items = r.json().get("results") or []
                return [
                    {
                        "title": str(it.get("title") or ""),
                        "url": str(it.get("url") or ""),
                        "snippet": str(it.get("content") or "")[:300],
                    }
                    for it in items[:max_results]
                ]

    # Public DuckDuckGo HTML fallback (zero API key required)
    with httpx.Client(timeout=12.0, follow_redirects=True) as client:
        r = client.post(
            "https://html.duckduckgo.com/html/",
            data={"q": query},
            headers={"User-Agent": _UA},
        )
        if r.status_code >= 400:
            return []
        body = r.text

    results: list[dict[str, str]] = []
    for m in re.finditer(
        r'<a[^>]+class="result__a"[^>]+href="([^"]+)"[^>]*>(.*?)</a>.*?'
        r'<a[^>]+class="result__snippet"[^>]*>(.*?)</a>',
        body,
        re.S | re.I,
    ):
        href = html.unescape(m.group(1))
        title = html.unescape(re.sub(r"<[^>]+>", "", m.group(2))).strip()
        snip = html.unescape(re.sub(r"<[^>]+>", "", m.group(3))).strip()
        if title:
            results.append({"title": title, "url": href, "snippet": snip[:280]})
        if len(results) >= max_results:
            break
    return results


def _vision_summarize_share(
    provider: LLMProvider,
    rec: dict[str, Any],
    *,
    focus: str = "",
) -> tuple[str, int]:
    """Run multimodal Vision summarization over a cached/parsed Xiaohongshu or Bilibili share record."""
    parts: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": (
                "请阅读以下分享帖子原文与附带的配图拼图，提取其中全部核心信息并输出结构化中文总结"
                "（如有图里的文字、清单、水果/物品名称、架构图、步骤或结论，请务必看图读出来）。\n"
                + (f"用户特别关注：{focus}\n" if focus else "")
                + f"\n【原帖信息】\n{rec.get('text', '')}"
            ),
        }
    ]
    attached = 0
    for img_str in (rec.get("image_paths") or ())[:3]:
        p = Path(img_str)
        if p.is_file():
            b64 = base64.b64encode(p.read_bytes()).decode("ascii")
            parts.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
            attached += 1

    resp = provider.chat(
        instructions="你是精准的多模态图文速读助手。忠实读出配图和正文里的真实要点，条理清晰、不编造，控制在 350 字以内。",
        messages=[{"role": "user", "content": parts}],
        tools=(),
        timeout_s=45.0,
    )
    summary = resp.content.strip() or "未能提炼出图文摘要。"
    return summary, attached


def _h_url_summary(ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
    if ctx.provider is None:
        return ToolResult(ok=False, display_text="模型后端未就绪。", error="no_provider")
    raw = str(args.get("url") or ctx.raw_args)
    urls = extract_urls(raw)
    if not urls:
        return ToolResult(ok=False, display_text="用法：/摘要 <http/https链接>", llm_summary="未提供有效公网链接", error="missing_url")
    url = urls[0]
    try:
        host = (urllib.parse.urlparse(url).hostname or "").lower()
        media_dir = ctx.config.media_dir if ctx.config is not None else None
        rich_res: tuple[str, tuple[OutboundItem, ...], dict[str, Any]] | None = None
        max_vbytes = max(0, int(ctx.config.max_video_mb)) * 1024 * 1024 if ctx.config is not None else 100 * 1024 * 1024
        target_vbytes = max(0, int(ctx.config.video_target_mb)) * 1024 * 1024 if ctx.config is not None else 23 * 1024 * 1024
        if media_dir is not None and any(d in host for d in ("xiaohongshu.com", "xhslink.com", "rednote.com")):
            rich_res = parse_xiaohongshu_rich(
                url, media_dir, max_video_bytes=max_vbytes, video_target_bytes=target_vbytes
            )
        elif media_dir is not None and any(d in host for d in ("bilibili.com", "b23.tv")):
            rich_res = parse_bilibili_rich(
                url, media_dir, max_video_bytes=max_vbytes, video_target_bytes=target_vbytes
            )
        elif media_dir is not None and any(d in host for d in ("x.com", "twitter.com")):
            rich_res = parse_twitter_rich(
                url, media_dir, max_video_bytes=max_vbytes, video_target_bytes=target_vbytes
            )

        if rich_res is not None:
            meta_text, outbound_media, cache_rec = rich_res
            save_last_share(ctx.db, ctx.scope.scope_id, cache_rec)
            vision_summary, attached = _vision_summarize_share(ctx.provider, cache_rec)
            combined = f"{meta_text}\n\n📝 图文内容解读（已读 {attached} 张拼图）：\n{vision_summary}" if attached else f"{meta_text}\n\n{vision_summary}"
            return ToolResult(
                ok=True,
                data={"attached_sheets": attached, "platform": cache_rec.get("platform", "")},
                display_text=combined,
                llm_summary=combined,
                outbound_media=outbound_media,
            )

        text = summarize_url(ctx.provider, url, media_dir=media_dir)
        return ToolResult(ok=True, display_text=text, llm_summary=text)
    except Exception as exc:
        msg = f"摘要失败：{exc}"
        return ToolResult(ok=False, display_text=msg, llm_summary=msg, error=str(exc))


def _h_web_search(ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
    if ctx.provider is None:
        return ToolResult(ok=False, display_text="模型后端未就绪。", error="no_provider")
    query = str(args.get("query") or ctx.raw_args).strip()
    if not query:
        return ToolResult(ok=False, display_text="用法：/搜 <搜索问题>", llm_summary="缺少搜索关键词", error="empty_query")

    try:
        snippets = _search_web_snippets(query, max_results=5)
    except Exception as exc:
        msg = f"联网检索失败：{exc}"
        return ToolResult(ok=False, display_text=msg, llm_summary=msg, error=str(exc))

    if not snippets:
        msg = f"未检索到关于「{query}」的公开结果，请换个关键词试试。"
        return ToolResult(ok=False, display_text=msg, llm_summary=msg, error="no_results")

    context_lines = [
        f"{i}. {it['title']}\n   {it['snippet']}\n   {it['url']}"
        for i, it in enumerate(snippets, 1)
    ]
    resp = ctx.provider.chat(
        instructions=(
            "你是简洁准确的中文搜索问答助手。请严格基于给定搜索摘要回答用户问题，"
            "控制在 220 字以内，给出直接结论；如果信息不足请如实说明。"
        ),
        messages=[
            {
                "role": "user",
                "content": f"问题：{query}\n\n搜索结果：\n" + "\n".join(context_lines),
            }
        ],
        tools=(),
        timeout_s=30.0,
    )
    answer = resp.content.strip() or "整理搜索结果失败。"
    text = f"🔎 「{query}」\n{answer}"
    return ToolResult(ok=True, display_text=text, llm_summary=text)


def _h_summarize_recent_share(ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
    if ctx.provider is None:
        return ToolResult(ok=False, display_text="模型后端未就绪。", error="no_provider")
    rec = load_last_share(ctx.db, ctx.scope.scope_id)
    outbound_media: tuple[OutboundItem, ...] = ()
    if not rec and ctx.scope.scope_type == "group" and ctx.config is not None:
        # Fallback: scan recent ambient group messages for an un-cached Xiaohongshu/Bilibili link
        with ctx.db.read() as conn:
            rows = conn.execute(
                "SELECT content FROM group_messages WHERE scope_id = ? AND is_bot = 0 ORDER BY id DESC LIMIT 30",
                (ctx.scope.scope_id,),
            ).fetchall()
        for r in rows:
            for u in extract_urls(str(r["content"] or "")):
                host = (urllib.parse.urlparse(u).hostname or "").lower()
                rich_res: tuple[str, tuple[OutboundItem, ...], dict[str, Any]] | None = None
                try:
                    if any(d in host for d in ("xiaohongshu.com", "xhslink.com", "rednote.com")):
                        rich_res = parse_xiaohongshu_rich(u, ctx.config.media_dir)
                    elif any(d in host for d in ("bilibili.com", "b23.tv")):
                        rich_res = parse_bilibili_rich(u, ctx.config.media_dir)
                except Exception:
                    rich_res = None
                if rich_res is not None:
                    _, outbound_media, rec = rich_res
                    save_last_share(ctx.db, ctx.scope.scope_id, rec)
                    break
            if rec:
                break
    if not rec:
        msg = "当前会话最近没有缓存到小红书/B站分享卡片，请先转发链接或把链接发给我哦～"
        return ToolResult(ok=False, display_text=msg, llm_summary=msg, error="no_recent_share")

    focus = str(args.get("focus") or "").strip()
    summary, attached = _vision_summarize_share(ctx.provider, rec, focus=focus)
    header = f"📝 图文深度总结（已读 {attached} 张拼图）\n" if attached else "📝 分享内容总结\n"
    text = header + summary
    return ToolResult(
        ok=True,
        data={"attached_sheets": attached},
        display_text=text,
        llm_summary=text,
        outbound_media=outbound_media,
    )


def _h_read_url(ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
    url = str(args.get("url") or "").strip()
    if url:
        return _h_url_summary(ctx, {"url": url})
    return _h_summarize_recent_share(ctx, {"focus": str(args.get("focus") or "").strip()})


def register_web_tools(registry: ToolRegistry) -> None:
    registry.register(
        ToolSpec(
            name="read_url",
            expose_to_llm=True,
            expensive=True,
            description=(
                "读取公网网页/GitHub/小红书/B站链接的正文与配图内容（带 SSRF 防护）；"
                "不传 url 时自动读取当前会话最近缓存或刚发的小红书/B站分享卡片与配图。"
            ),
            parameters_schema={
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "可选：公网 http/https 链接；留空则读取本会话最近的分享卡片"},
                    "focus": {"type": "string", "description": "可选：希望重点关注的内容方向"},
                },
                "additionalProperties": False,
            },
            handler=_h_read_url,
        )
    )
    registry.register(
        ToolSpec(
            name="summarize_recent_share",
            commands=("/总结卡片",),
            expose_to_llm=False,
            expensive=True,
            help_group="实用",
            help_usage="/总结卡片",
            help_desc="AI 视觉深度总结刚发的小红书/B站图文内容",
            handler=_h_summarize_recent_share,
        )
    )
    registry.register(
        ToolSpec(
            name="url_summary",
            commands=("/摘要", "/tldr"),
            expose_to_llm=False,
            expensive=True,
            help_group="实用",
            help_usage="/摘要 <链接>",
            help_desc="速读公网文章或 GitHub 仓库",
            handler=_h_url_summary,
        )
    )
    registry.register(
        ToolSpec(
            name="web_search",
            commands=("/搜", "/search"),
            expose_to_llm=True,
            expensive=True,
            help_group="实用",
            help_usage="/搜 <关键词>",
            help_desc="联网搜索并整理精简答案",
            description="当用户询问实时信息、新闻、天气、最新资料或明确要求上网查时调用此联网搜索工具。",
            parameters_schema={
                "type": "object",
                "properties": {"query": {"type": "string", "description": "搜索关键词或问题"}},
                "required": ["query"],
                "additionalProperties": False,
            },
            handler=_h_web_search,
        )
    )
