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
