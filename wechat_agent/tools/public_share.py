"""Read supported public, script-rendered shares in a disposable Chromium process."""
from __future__ import annotations

import functools
import html
import ipaddress
import logging
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import tempfile
import threading
import time
from urllib.parse import urljoin, urlsplit

_SLOT = threading.BoundedSemaphore(1)
_LOG = logging.getLogger(__name__)
_NAV_TIMEOUT, _CONTENT_TIMEOUT = 2, 3
_GOODS = "www.xiaohongshu.com"
_XHS = ("xiaohongshu.com", "xhscdn.com", "xhscdn.net")
_WEIBO = ("weibo.com", "weibo.cn", "sinaimg.cn", "sinaimg.com", "sina.cn", "sina.com.cn")


def public_target(url: str) -> str:
    """Only open recognized public IDs. Never send a share token to the browser."""
    try:
        p = urlsplit(url)
    except ValueError:
        return ""
    if p.scheme not in ("https", "http"):
        return ""
    host = p.netloc.lower()
    path = p.path.rstrip("/")
    if host in (_GOODS, "xiaohongshu.com") and re.fullmatch(r"/goods-detail/[a-fA-F0-9]{24}", path):
        return f"https://{_GOODS}{path}"
    if host in ("weibo.com", "www.weibo.com") and re.fullmatch(r"/[0-9]{1,20}/[a-zA-Z0-9]{3,24}", path):
        return "https://weibo.com" + path
    if host == "m.weibo.cn" and re.fullmatch(r"/(?:status|detail)/[a-zA-Z0-9]{3,24}", path):
        return "https://m.weibo.cn" + path
    return ""


def render_public_share(url: str, timeout: float = 16) -> str | None:
    """One renderer at a time. Queueing, process startup and network share the same budget."""
    target = public_target(url)
    python = Path(__file__).resolve().parents[2] / ".venv-browser" / "bin" / "python"
    if not target or not python.is_file() or timeout <= 1:
        return None
    started = time.monotonic()
    until = started + min(22, timeout)

    def failed(reason: str) -> None:
        _LOG.warning("public_share site=%s reason=%s elapsed_ms=%d", urlsplit(target).hostname,
                     reason, (time.monotonic() - started) * 1000)

    if not _SLOT.acquire(timeout=min(8, timeout - 1)):
        failed("queue_timeout")
        return None
    try:
        left = until - time.monotonic()
        if left <= 1:
            failed("budget_exhausted")
            return None
        # No model credentials, proxy variables, account profile or original query parameters.
        with tempfile.TemporaryDirectory(prefix="agent-reader-") as home:
            budget = min(14, left)
            # The subprocess shares the host's monotonic clock. Reserve time for Chrome to exit.
            stop_at = time.monotonic() + budget - 0.65
            res = subprocess.run(
                [str(python), "-I", "-B", str(Path(__file__).resolve()), str(stop_at)], input=target,
                cwd=home, env={"HOME": home, "TMPDIR": home, "PATH": os.defpath, "LANG": "C.UTF-8"},
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, encoding="utf8",
                timeout=budget, check=False,
            )
            if res.returncode == 0 and res.stdout.strip():
                return res.stdout.strip()[:3500]
            failed({0: "no_content", _NAV_TIMEOUT: "navigation_timeout",
                    _CONTENT_TIMEOUT: "content_timeout"}.get(res.returncode, "browser_error"))
    except subprocess.TimeoutExpired:
        failed("worker_timeout")
    except (OSError, UnicodeError):
        failed("worker_error")
    finally:
        _SLOT.release()
    return None


@functools.lru_cache(maxsize=100)
def _public_host(host: str) -> bool:
    ips = [ipaddress.ip_address(info[4][0]) for info in socket.getaddrinfo(host, 443)]
    return bool(ips) and all(ip.is_global and not ip.is_private and not ip.is_multicast
                             and not ip.is_reserved for ip in ips)


def _allowed(url: str, domains: tuple[str, ...]) -> bool:
    p = urlsplit(url)
    host = p.hostname or ""
    return (p.scheme == "https" and re.fullmatch(r"[a-z0-9.-]+", host) is not None
            and p.netloc.lower() in (host, host + ":443")
            and any(host == d or host.endswith("." + d) for d in domains) and _public_host(host))


def _extract(page, target: str, goods: bool) -> str:
    if goods:
        root = page.locator(".basic-container").first
        title = root.locator(".description-container").first.inner_text()
        price = root.locator(".price-container .price").first
        sold = root.locator(".price-container .spu-text").first
        parts = [" ".join(title.split())]
        if price.count():
            parts.append("页面标价：" + "".join(price.inner_text().split()))
        if sold.count():
            parts.append(" ".join(sold.inner_text().split()))
        text = "\n".join(parts) if parts[0] else ""
    else:
        post = page.locator("article .wbpro-feed-content, .card-main .weibo-text").first
        text = post.inner_text().strip()
    if public_target(page.url) != target or text in ("小红书", "微博", "Sina Visitor System"):
        return ""
    return text[:3500]


def _remaining_ms(until: float) -> int:
    return max(1, int((until - time.monotonic()) * 1000))


def _read_page(page, target: str, goods: bool, until: float) -> str:
    page.goto(target, wait_until="commit", timeout=min(7000, _remaining_ms(until)))
    page.set_default_timeout(_remaining_ms(until))
    return _extract(page, target, goods)


def _browse(target: str, until: float = 0) -> str:
    from playwright.sync_api import TimeoutError as PageTimeout, sync_playwright

    goods = urlsplit(target).hostname == _GOODS
    domains = _XHS if goods else _WEIBO
    until = until or time.monotonic() + 13
    count = 0

    def route_request(route):
        nonlocal count
        count += 1
        req = route.request
        try:
            if (count <= 100 and req.resource_type in ("document", "script", "stylesheet", "xhr", "fetch")
                    and req.method in ("GET", "POST", "OPTIONS") and _allowed(req.url, domains)):
                # Fetch one hop at a time. Never let a redirect go to another network.
                resp = route.fetch(max_redirects=0, timeout=min(6000, _remaining_ms(until)))
                if not 300 <= resp.status < 400:
                    return route.fulfill(response=resp)
                dest = urljoin(req.url, resp.headers.get("location", ""))
                # A browser redirect would bypass Playwright's next request handler.
                # A new navigation goes through the same allowlist and DNS checks.
                if req.resource_type == "document" and req.method == "GET" and _allowed(dest, domains):
                    return route.fulfill(status=200, content_type="text/html",
                                         body=f'<meta http-equiv="refresh" content="0;url={html.escape(dest)}">')
        except Exception:
            pass
        route.abort()

    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            executable_path="/opt/google/chrome/chrome", chromium_sandbox=True, headless=True,
            args=["--proxy-server=http://127.0.0.1:0", "--proxy-bypass-list=<-loopback>",
                  "--force-webrtc-ip-handling-policy=disable_non_proxied_udp"],
        )
        try:
            ctx = browser.new_context(service_workers="block", accept_downloads=False, locale="zh-CN")
            ctx.route("**/*", route_request)
            ctx.route_web_socket("**/*", lambda ws: ws.close())
            page = ctx.new_page()
            try:
                return _read_page(page, target, goods, until)
            except PageTimeout:
                raise SystemExit(_NAV_TIMEOUT if page.url == "about:blank" else _CONTENT_TIMEOUT)
        finally:
            browser.close()


if __name__ == "__main__":
    address = public_target(sys.stdin.read(512))
    if address:
        print(_browse(address, float(sys.argv[1]) if len(sys.argv) > 1 else 0))
