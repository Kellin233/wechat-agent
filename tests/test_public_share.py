from unittest.mock import Mock

import pytest

from wechat_agent.tools import public_share as reader


@pytest.mark.parametrize("url", [
    "https://weibo.com.example.org/1234/Abcd", "https://weibo.com:8080/1234/Abcd",
    "https://www.xiaohongshu.com/explore/abcdefabc001234567890001",
    "https://weibo.com@localhost/1234/Post", "https://weibo.com/../target",
    "https://www.xiaohongshu.com/goods-detail/not-an-id", "file:///etc/hosts", "https://[bad",
])
def test_only_supported_public_pages(url):
    assert reader.public_target(url) == ""


def test_network_allowlist_and_mixed_dns_answers(monkeypatch):
    reader._public_host.cache_clear()
    dns = Mock(return_value=[(0, 0, 0, "", (ip, 443)) for ip in ("8.8.8.8", "127.0.0.1")])
    monkeypatch.setattr(reader.socket, "getaddrinfo", dns)
    for url in ("http://weibo.com", "https://other.test", "https://a.weibo.com:80",
                "https://a.weibo.com@localhost", "https://localhost\\@a.weibo.com"):
        assert not reader._allowed(url, reader._WEIBO)
    dns.assert_not_called()
    assert not reader._allowed("https://a.weibo.com", reader._WEIBO)
    reader._public_host.cache_clear()


def test_wrong_post_never_accepted():
    page = Mock(url="https://weibo.com/1234/Other")
    page.locator.return_value.first.inner_text.return_value = "另一篇微博"
    assert not reader._extract(page, "https://weibo.com/1234/Example", False)


def test_content_wait_uses_remaining_browser_budget(monkeypatch):
    now = 5.0
    monkeypatch.setattr(reader.time, "monotonic", lambda: now)
    page = Mock(url="https://weibo.com/1234/Example")
    page.locator.return_value.first.inner_text.return_value = "慢页面正文"

    def navigate(*args, **kwargs):
        nonlocal now
        now += 2

    page.goto.side_effect = navigate
    assert reader._read_page(page, page.url, False, until=18.0) == "慢页面正文"
    assert page.set_default_timeout.call_args.args[0] == 11000
    assert reader._remaining_ms(6.0) == 1  # 0 disables Playwright's timeout


@pytest.mark.parametrize("status,reason", [(2, "navigation_timeout"), (3, "content_timeout"),
                                           (0, "no_content"), (1, "browser_error")])
def test_failed_render_logs_only_safe_diagnostics(monkeypatch, caplog, status, reason):
    monkeypatch.setattr(reader.Path, "is_file", lambda p: True)
    run = Mock(return_value=Mock(returncode=status, stdout="", stderr="private-debug"))
    monkeypatch.setattr(reader.subprocess, "run", run)
    assert reader.render_public_share("https://weibo.com/1234/SecretID?token=private", timeout=6) is None
    assert run.call_args.kwargs["timeout"] <= 6
    assert reason in caplog.text and "elapsed_ms=" in caplog.text and "weibo" in caplog.text
    assert "private" not in caplog.text and "SecretID" not in caplog.text
