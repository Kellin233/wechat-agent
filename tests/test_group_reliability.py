import json
from dataclasses import replace
from threading import Event
from unittest.mock import Mock

import httpx
import pytest

from test_self_nick_suffix_mention import _make_runtime, _event, _sync_heartbeat_members, DISPLAY_NAME
from test_web_search_failure import _install_transport, _make_ctx
from wechat_agent.core.loop import AgentLoop
from wechat_agent.core.tools import ToolRegistry, ToolSpec
from wechat_agent.tools import web
from wechat_agent.types import LLMResponse, ToolCall, ToolResult


def test_keyless_search_changes_source(monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)

    def handler(req):
        if req.url.host == "html.duckduckgo.com":
            return httpx.Response(200, text="challenge")
        assert req.url.host == "cn.bing.com" and req.url.params["format"] == "rss"
        return httpx.Response(200, text="""<rss><channel>
          <item><title>bad</title><link>javascript:void(0)</link></item>
          <item><title>Guide</title><link>https://example.org/</link>
          <description>One &amp; two</description></item></channel></rss>""")
    _install_transport(monkeypatch, handler)
    result = web._search_web_with_fallback("guide")
    assert result["providers_tried"] == ["duckduckgo", "bing"]
    assert result["snippets"] == [{"title":"Guide","url":"https://example.org/","snippet":"One & two"}]


@pytest.mark.parametrize("conflict", ["none", "alias", "other_id"])
def test_short_group_nick(tmp_path, conflict):
    rt, main, planner = _make_runtime(tmp_path)
    _sync_heartbeat_members(rt, extra_members=[{"id":"other","name":"Bob","aliases":["合成助手"]}]
                            if conflict == "alias" else [])
    rt.sync_heartbeat(startup=False, self_nick=DISPLAY_NAME)
    event = _event("short", "@合成助手\u2005看看这个", mentioned=False)
    if conflict == "other_id":
        event = replace(event, mentioned_user_ids=("other",))
    planner.action = "skip"
    rt.handle_event(event)
    assert bool(main.calls) == (conflict == "none")
    if main.calls:
        assert not planner.calls


@pytest.mark.parametrize("failure", ["deadline", "limit", "model_timeout"])
def test_partial_result(tmp_path, monkeypatch, failure):
    ctx = _make_ctx(tmp_path)
    clock = [100.]
    monkeypatch.setattr("wechat_agent.core.loop.time.monotonic", lambda: clock[0])

    def read(ctx, args):
        if failure == "deadline":
            clock[0] += 40
        return ToolResult(ok=True, display_text="已查到资料 @alice")
    reg = ToolRegistry()
    reg.register(ToolSpec(name="read_url", handler=read, expose_to_llm=True))
    provider = Mock()
    provider.chat.side_effect = [LLMResponse(tool_calls=(ToolCall("id","read_url",{}),)),
                                 httpx.ReadTimeout("timeout")]
    loop = AgentLoop(provider=provider, registry=reg, db=ctx.db, config=ctx.config,
                     turn_timeout_s=30, max_model_turns=1 if failure == "limit" else 3)
    msg = {"role":"user", "content":"查一下"}
    out = loop.run(scope=ctx.scope, actor=ctx.actor, memory=ctx.memory,
                   messages=[msg], instructions="", persisted_user_message=msg)
    assert "已查到资料" in out.final_text and "@alice" not in out.final_text
    assert out.turn_messages[-1]["content"] == out.final_text


@pytest.mark.parametrize("mode", ["long","short","blocked","failure"])
def test_auto_post(tmp_path, monkeypatch, mode):
    text = "🐦 X/Twitter | Demo\n" + "公开内容" * (4 if mode == "short" else 180)
    rec = {"platform":"x", "text":text, "nsfw_blocked":mode == "blocked"}
    monkeypatch.setattr(web, "parse_twitter_rich", lambda *a, **kw: (text, (), rec))
    provider = Mock()
    provider.chat.return_value = LLMResponse(content="重点 @alice")
    if mode == "failure":
        provider.chat.side_effect = httpx.ReadTimeout("timeout")
    out, _, saved = web.build_auto_url_reply(provider=provider, url="https://x.com/demo/status/9001001",
                                              media_dir=tmp_path, cache_ttl_s=0)
    assert provider.chat.call_count == int(mode in ("long","failure"))
    assert saved["text"] == text
    if mode == "long":
        assert out.startswith("摘要") and "重点" in out and "@alice" not in out and text in out
    else:
        assert out == text


def test_unreadable_url_can_retry(tmp_path, monkeypatch):
    rt, _, _ = _make_runtime(tmp_path)
    with rt.db.transaction() as conn:
        conn.execute("INSERT OR REPLACE INTO group_settings "
                     "(scope_id, conversation_id, auto_url_summary, updated_at) "
                     "VALUES ('group:g_suffix@chatroom', 'g_suffix@chatroom', 1, 1)")
    build = Mock(side_effect=[("", (), None), ("可读内容", (), None)])
    monkeypatch.setattr("wechat_agent.core.session.build_auto_url_reply", build)
    url = "https://example.org/article"
    first, second, repeat = [rt.handle_event(_event(str(i), url, mentioned=False)) for i in range(3)]
    assert first.reason == "auto_url_unreadable_skipped"
    assert second.reply_text == "可读内容"
    assert repeat.reason == "auto_url_duplicate_skipped"


def test_x_downloads_preserve_order(monkeypatch, tmp_path):
    started = Event()

    def download(url, **kwargs):
        if url.endswith("1"):
            if not started.wait(1):
                return None
        else:
            started.set()
        return url[-1:].encode()
    photos = [{"url": f"https://example.org/{n}"} for n in (1, 2)]
    payload = {"tweet": {"text": "demo", "media": {"photos": photos}}}
    monkeypatch.setattr(web, "_fetch_with_per_hop_ssrf_guard",
                        lambda *a, **kw: ("", "", json.dumps(payload).encode()))
    monkeypatch.setattr(web, "_download_image_bytes", download)
    save = Mock(return_value=[])
    monkeypatch.setattr(web, "_save_original_images", save)
    web.parse_twitter_rich("https://x.com/demo/status/22223333", tmp_path)
    assert save.call_args.args[0] == [b"1", b"2"]
