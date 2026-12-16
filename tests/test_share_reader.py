"""Offline regression tests for quoted shares."""
import time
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
                          event_id="q", provider=provider,
                          config=SimpleNamespace(media_dir=tmp_path, max_video_mb=30, video_target_mb=14),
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


@pytest.mark.parametrize("url,title", [(WEIBO, "Sina Visitor System"), (A, "小红书")])
def test_placeholder_never_passed_to_model(ctx, monkeypatch, url, title):
    page = {"url": url, "title": title, "content": title, "image_urls": []}
    monkeypatch.setattr(web, "fetch_url_text", lambda *a, **kw: page)
    monkeypatch.setattr(web, "parse_xiaohongshu_rich", lambda *a, **kw: None)
    monkeypatch.setattr(web, "render_public_share", lambda *a, **kw: None, raising=False)
    ctx.provider.chat.return_value.content = "错误摘要"
    text, items, _ = web.build_auto_url_reply(provider=ctx.provider, url=url,
        media_dir=ctx.config.media_dir, fallback_text="[分享卡片] 示例标题\n链接：" + url)
    assert not ctx.provider.chat.called and not items
    assert title not in text and "示例标题" in text and "分享卡片" in text
    assert not web._h_read_url(ctx, {"url": url}).ok


@pytest.mark.parametrize(("url", "body"), [
    (A, "商品甲\n页面标价 ¥59\n已售 20"),
    (WEIBO, "这是微博原帖正文。"),
])
def test_shared_read_path_strips_tracking_and_serves_real_content(ctx, monkeypatch, url, body):
    render = Mock(return_value=body)
    monkeypatch.setattr(web, "render_public_share", render, raising=False)
    monkeypatch.setattr(web, "fetch_url_text", lambda *a, **kw: {"title": "小红书", "content": "小红书"})
    monkeypatch.setattr(web, "parse_xiaohongshu_rich", lambda *a, **kw: None)
    dirty = url + "?share_id=fixture#other"
    text, items, rec = web.build_auto_url_reply(provider=ctx.provider, url=dirty, media_dir=ctx.config.media_dir)
    assert body in text and "fixture" not in text and not items
    assert rec["url"] == url and render.call_args.args[0] == url
    assert not ctx.provider.chat.called
    res = web._h_read_url(ctx, {"url": url})
    assert res.ok and body in res.llm_summary and render.call_count == 1
    web.clear_url_result_cache()
    res = web._h_read_url(ctx, {"url": dirty})
    assert res.ok and body in res.llm_summary and render.call_count == 2


def test_no_cached_failure_or_cross_group_caption(ctx, monkeypatch):
    render = Mock(side_effect=[None, "成功获取的正文"])
    monkeypatch.setattr(web, "render_public_share", render, raising=False)
    def send(title):
        return web.build_auto_url_reply(provider=ctx.provider, url=WEIBO,
            media_dir=ctx.config.media_dir, fallback_text=f"[分享卡片] {title}\n链接：{WEIBO}")
    assert "上个群" in send("上个群")[0]
    text = send("本群")[0]
    assert "成功获取的正文" in text and "上个群" not in text
    assert render.call_count == 2


def test_expired_budget_and_content_filter(ctx, monkeypatch):
    render = Mock(return_value="OnlyFans #nsfw porn")
    monkeypatch.setattr(web, "render_public_share", render, raising=False)
    ctx.deadline_monotonic = time.monotonic() + .5
    assert not web._h_read_url(ctx, {"url": WEIBO}).ok
    assert not render.called
    ctx.deadline_monotonic = 0
    assert web._h_read_url(ctx, {"url": WEIBO}).data["nsfw_blocked"]
    assert not ctx.provider.chat.called


def test_known_visitor_page_never_reaches_generic_summary(ctx, monkeypatch):
    monkeypatch.setattr(web, "fetch_url_text", lambda *a, **kw: {
        "title": "Sina Visitor System", "content": "Sina Visitor System", "image_urls": [],
        "url": "https://passport.weibo.com/visitor/"})
    reply = web.build_auto_url_reply(provider=ctx.provider, url="https://t.cn/example",
                                     media_dir=ctx.config.media_dir)
    assert not ctx.provider.chat.called
    assert "验证" in reply[0] and "Sina Visitor" not in reply[0]


def test_short_link_resolves_to_product_instead_of_summarizing_an_empty_page(ctx, monkeypatch):
    link = "https://xhslink.com/example"
    monkeypatch.setattr(web, "parse_xiaohongshu_rich", lambda *a, **kw: None)
    monkeypatch.setattr(web, "fetch_url_text", lambda *a, **kw: {
        "url": A + "?share_id=fixture", "title": "小红书", "content": "小红书", "image_urls": []})
    render = Mock(return_value="商品甲\n页面标价：¥59")
    monkeypatch.setattr(web, "render_public_share", render, raising=False)
    text = web.build_auto_url_reply(provider=ctx.provider, url=link, media_dir=ctx.config.media_dir)[0]
    assert "¥59" in text and "fixture" not in text and render.call_args.args[0] == A
    assert not ctx.provider.chat.called


def test_product_cache_expires_after_five_minutes(ctx, monkeypatch):
    render = Mock(side_effect=["商品甲 ¥59", "商品甲 ¥79"])
    monkeypatch.setattr(web, "render_public_share", render, raising=False)
    now = time.time()
    monkeypatch.setattr(web.time, "time", lambda: now)
    monkeypatch.setattr(web, "parse_xiaohongshu_rich", lambda *a, **kw: None)
    monkeypatch.setattr(web, "fetch_url_text", lambda *a, **kw: {"url": A, "title": "", "content": ""})
    web.build_auto_url_reply(provider=ctx.provider, url=A, media_dir=ctx.config.media_dir)
    now += 301
    assert "¥79" in web._h_read_url(ctx, {"url": A}).llm_summary
