"""Offline regression tests for quoted shares."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from wechat_agent.storage.db import Database
from wechat_agent.tools import web
from wechat_agent.types import ToolResult

A = "https://www.xiaohongshu.com/goods-detail/abcdefabc001234567890001"
B = "https://www.xiaohongshu.com/goods-detail/abcdefabc001234567890002"
WEIBO = "https://weibo.com/1234/Example123"
OTHER = "https://x.com/example/status/1234"


@pytest.fixture
def ctx(tmp_path):
    web.clear_url_result_cache()
    db = Database(tmp_path / "agent.db")
    provider = Mock()
    provider.chat.return_value.content = "unrelated"
    yield SimpleNamespace(db=db, scope=SimpleNamespace(scope_id="g", scope_type="group"),
                          event_id="q", provider=provider, config=SimpleNamespace(media_dir=tmp_path),
                          deadline_monotonic=0, raw_args="")
    db.close()
    web.clear_url_result_cache()


def add(ctx, eid, content, *, kind="text", account="a", scope="g", ref="", quote="", when=1):
    with ctx.db.transaction() as c:
        c.execute("INSERT INTO normalized_messages "
                  "(event_id,account_id,scope_id,sender_id,sender_name,is_bot,msg_type,content,refer_event_id,"
                  "refer_summary,source_time,created_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                  (eid,account,scope,"user","Tester",int(eid.startswith("bot:")),kind,content,ref,quote,when,when))


def shares(ctx):
    web.save_last_share(ctx.db, "g", {"url": OTHER, "platform": "x", "text": "unrelated"})
    add(ctx, "a", "分享商品一\n链接：" + A, kind="card")
    add(ctx, "bot:a", "第一件商品的页面信息未能完整读取。", when=2)
    add(ctx, "b", "分享商品二\n链接：" + B, kind="card", when=3)
    add(ctx, "bot:b", "第二件商品的页面信息未能完整读取。", when=4)


@pytest.mark.parametrize("ref,quote,url", [
    ("a", "商品一", A), ("bot:a", "第一条", A),
    ("", "助手：第二件商品的页面信息未能完整读取。", B),
])
def test_read_url_binds_exact_quoted_card_or_its_reply(ctx, monkeypatch, ref, quote, url):
    shares(ctx)
    add(ctx, "q", "多少钱", kind="quote", ref=ref, quote=quote, when=5)
    read = Mock(return_value=ToolResult(ok=True))
    monkeypatch.setattr(web, "_h_url_summary", read)
    web._h_read_url(ctx, {"url": "", "focus": "售价"})
    read.assert_called_once_with(ctx, {"url": url, "focus": "售价"})


@pytest.mark.parametrize("failure", ["missing", "ambiguous", "account", "scope", "burst"])
def test_unknown_target_never_reuses_unrelated_cache(ctx, monkeypatch, failure):
    shares(ctx)
    quote = "助手：这条分享的完整描述和商品信息。"
    if failure == "ambiguous":
        for key in ("c", "d"):
            add(ctx, key, A if key == "c" else B)
            add(ctx, "bot:" + key, quote.split("：")[1])
    if failure in {"account", "scope"}:
        add(ctx, "foreign", A, **{failure: "other"})
    if failure == "burst":
        add(ctx, "q", "上面的商品价格呢", when=6)
    else:
        add(ctx, "q", "价格呢", kind="quote", quote=quote,
            ref="foreign" if failure in {"account", "scope"} else "", when=6)
    read = Mock()
    monkeypatch.setattr(web, "_h_url_summary", read)
    result = web._h_read_url(ctx, {})
    assert not result.ok and result.error == "share_target_unclear"
    assert not read.called and not ctx.provider.chat.called


def test_explicit_url_preserves_focus(ctx, monkeypatch):
    read = Mock(return_value=ToolResult(ok=True))
    monkeypatch.setattr(web, "_h_url_summary", read)
    web._h_read_url(ctx, {"url": WEIBO, "focus": "来源"})
    read.assert_called_once_with(ctx, {"url": WEIBO, "focus": "来源"})


def test_match_quoted_original_card_without_server_id(ctx):
    shares(ctx)
    add(ctx, "q", "多少钱", kind="quote", quote="昵称：分享商品一\n链接：" + A, when=5)
    assert web._share_target(ctx) == A


@pytest.mark.parametrize("when,expected", [(10, A), (86401, "")])
def test_unquoted_request_uses_only_recent_share(ctx, when, expected):
    add(ctx, "a", A, kind="card")
    add(ctx, "q", "上面的商品价格呢", when=when)
    assert web._share_target(ctx) == expected
