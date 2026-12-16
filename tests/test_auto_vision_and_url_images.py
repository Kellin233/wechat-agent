"""Tests for async auto-image captioning, multimodal URL image extraction, and anti-crawl silence."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Sequence

from wechat_agent.config import AgentConfig
from wechat_agent.core.preprocess import fold_ambient_messages_for_view
from wechat_agent.core.session import SessionRuntime
from wechat_agent.core.tools import ToolRegistry
from wechat_agent.storage.db import Database
from wechat_agent.tools.all import register_all_tools
from wechat_agent.tools.core_primitives import MAX_HISTORY_CHARS
from wechat_agent.tools.web import (
    build_auto_url_reply,
    extract_html_image_urls,
    parse_twitter_rich,
    summarize_url,
)
from wechat_agent.types import InboundEvent, LLMResponse, MediaAttachment


class _VisionCaptureProvider:
    def __init__(self, reply: str = "一张咖啡菜单截图，标价35元") -> None:
        self.reply = reply
        self.calls: list[dict[str, Any]] = []

    def chat(
        self,
        *,
        instructions: str,
        messages: Sequence[dict[str, Any]],
        tools: Sequence[dict[str, Any]] = (),
        timeout_s: float = 40.0,
        session_key: str = "",
    ) -> LLMResponse:
        self.calls.append({"instructions": instructions, "messages": list(messages), "session_key": session_key})
        return LLMResponse(content=self.reply)


def test_async_auto_image_caption_backfills_media_summary_for_ambient_view(tmp_path: Path) -> None:
    pdir = tmp_path / "personas"
    pdir.mkdir(parents=True, exist_ok=True)
    (pdir / "assistant.md").write_text("---\nname: 小助手\n---\n你是助手。", encoding="utf-8")

    cfg = AgentConfig(
        data_dir=tmp_path / "data",
        personas_dir=pdir,
        admin_user_id="wxid_admin",
        auto_image_caption=True,
    )
    cfg.media_dir.mkdir(parents=True, exist_ok=True)
    img_path = cfg.media_dir / "img_auto_test.jpg"
    img_path.write_bytes(b"\xff\xd8\xff\xe0" + b"0" * 128)

    db = Database(cfg.db_path)
    prov = _VisionCaptureProvider("一杯冰美式咖啡和甜点菜单截图")
    reg = ToolRegistry()
    register_all_tools(reg, config=cfg)
    rt = SessionRuntime(config=cfg, db=db, provider=prov, registry=reg)
    try:
        rt.sync_heartbeat(startup=True, self_nick="测试助手")
        rt.set_group_enabled("g_vis@chatroom", True, display_name="视觉群")

        out = rt.handle_event(
            InboundEvent(
                "evt-img-1",
                "g_vis@chatroom",
                True,
                "u1",
                "Alice",
                "[用户发送了一张图片]",
                False,
                media=(
                    MediaAttachment(
                        kind="image",
                        mime="image/jpeg",
                        local_path=str(img_path),
                        media_id="img_auto_test",
                    ),
                ),
            )
        )
        assert out.ambient_only is True

        # Wait briefly for background Vision thread to backfill media_summary
        deadline = time.time() + 3.0
        msum = ""
        while time.time() < deadline:
            with db.read() as conn:
                row = conn.execute(
                    "SELECT media_summary FROM normalized_messages WHERE media_id = 'img_auto_test'"
                ).fetchone()
                msum = str(row["media_summary"] or "") if row else ""
            if msum:
                break
            time.sleep(0.05)

        assert "冰美式" in msum
        assert len(prov.calls) == 1
        user_content = prov.calls[0]["messages"][0]["content"]
        assert isinstance(user_content, list) and any(p.get("type") == "image_url" for p in user_content)

        # Ambient view now surfaces the visual caption automatically!
        with db.read() as conn:
            amb = [
                dict(r)
                for r in conn.execute(
                    "SELECT sender_name, is_bot, msg_type, content, refer_summary, media_id, media_summary, source_time "
                    "FROM normalized_messages WHERE scope_id = 'group:g_vis@chatroom'"
                ).fetchall()
            ]
        lines = fold_ambient_messages_for_view(amb, max_output=20)
        assert any("img_auto_test" in ln and "冰美式" in ln for ln in lines)
    finally:
        db.close()


def test_extract_html_image_urls_filters_noise_and_keeps_article_images() -> None:
    sample_html = """
    <html><head>
      <meta property="og:image" content="https://cdn.example.com/cover.jpg" />
      <meta name="twitter:image" content="//cdn.example.com/card.png" />
    </head><body>
      <img src="/static/favicon.ico" />
      <img src="https://cdn.example.com/user_avatar_32.png" />
      <img src="data:image/png;base64,AAAA" />
      <img data-src="https://mmbiz.qpic.cn/mmbiz_jpg/article_chart_01/640" />
      <img src="/images/photo_big.jpg" />
    </body></html>
    """
    urls = extract_html_image_urls(sample_html, "https://blog.example.com/post/1", max_images=4)
    assert urls == [
        "https://cdn.example.com/cover.jpg",
        "https://cdn.example.com/card.png",
        "https://mmbiz.qpic.cn/mmbiz_jpg/article_chart_01/640",
        "https://blog.example.com/images/photo_big.jpg",
    ]


def test_summarize_url_attaches_images_and_auto_url_silently_skips_anti_crawl(
    tmp_path: Path, monkeypatch: Any
) -> None:
    import wechat_agent.tools.web as web_mod

    fake_jpeg = b"\xff\xd8\xff\xe0" + b"X" * 5000
    monkeypatch.setattr(
        web_mod,
        "fetch_url_text",
        lambda url, **kw: {
            "url": url,
            "title": "图文帖子",
            "content": "正文简述",
            "image_urls": ["https://cdn.example.com/pic1.jpg"],
        },
    )
    monkeypatch.setattr(web_mod, "_download_image_bytes", lambda url, **kw: fake_jpeg)

    prov = _VisionCaptureProvider("图文总结：配图展示了一张架构图。")
    res_text = summarize_url(prov, "https://example.com/article", media_dir=tmp_path)
    assert "已读图文" in res_text and "架构图" in res_text
    assert isinstance(prov.calls[0]["messages"][0]["content"], list)
    assert any(p.get("type") == "image_url" for p in prov.calls[0]["messages"][0]["content"])

    # Anti-crawl failure in auto_url mode MUST return empty (NEVER parrot fallback_text!)
    def _fail_fetch(url: str, **kw: Any) -> dict[str, Any]:
        raise ValueError("需要登录")

    monkeypatch.setattr(web_mod, "fetch_url_text", _fail_fetch)
    prov2 = _VisionCaptureProvider("不应被调用")
    summary, media, rec = build_auto_url_reply(
        provider=prov2,
        url="https://m.tb.cn/fake_item",
        media_dir=tmp_path,
        fallback_text="快来捡漏某个二手商品链接",
    )
    assert summary == "" and media == () and rec is None
    assert len(prov2.calls) == 0


def test_parse_twitter_rich_extracts_text_quote_and_images(tmp_path: Path, monkeypatch: Any) -> None:
    import wechat_agent.tools.web as web_mod

    fx_payload = {
        "tweet": {
            "text": "Hello from X!",
            "likes": 12000,
            "retweets": 300,
            "replies": 45,
            "author": {"name": "AliceDev", "screen_name": "alicedev"},
            "quote": {"text": "Quoted context", "author": {"name": "Bob"}},
            "media": {"photos": [{"url": "https://pbs.twimg.com/media/demo1.jpg"}]},
        }
    }
    monkeypatch.setattr(
        web_mod,
        "_fetch_with_per_hop_ssrf_guard",
        lambda url, **kw: (url, "application/json", json.dumps(fx_payload).encode("utf-8")),
    )
    # Build a valid 10x10 JPEG via Pillow if installed, else empty bytes
    try:
        from PIL import Image
        import io

        buf = io.BytesIO()
        Image.new("RGB", (20, 20), color=(255, 100, 50)).save(buf, format="JPEG")
        valid_jpg = buf.getvalue()
    except Exception:
        valid_jpg = b""

    monkeypatch.setattr(web_mod, "_download_image_bytes", lambda url, **kw: valid_jpg or None)
    parsed = parse_twitter_rich("https://x.com/alicedev/status/1234567890", tmp_path)
    assert parsed is not None
    meta_text, outbound_media, cache_rec = parsed
    assert "AliceDev" in meta_text and "Hello from X!" in meta_text and "Quoted context" in meta_text
    assert cache_rec["platform"] == "x"
    if valid_jpg:
        assert len(outbound_media) == 1
        assert len(cache_rec["image_paths"]) == 1

    assert MAX_HISTORY_CHARS == 20000


def test_parse_xiaohongshu_rich_sends_individual_original_images(tmp_path: Path, monkeypatch: Any) -> None:
    import wechat_agent.tools.web as web_mod

    state = {
        "noteData": {
            "data": {
                "noteData": {
                    "title": "水果合集",
                    "desc": "三种好吃水果",
                    "type": "normal",
                    "user": {"nickName": "测试博主"},
                    "interactInfo": {"likedCount": 120, "collectedCount": 40, "commentCount": 15},
                    "imageList": [
                        {"url": "https://img.example.com/1.jpg"},
                        {"url": "https://img.example.com/2.jpg"},
                        {"url": "https://img.example.com/3.jpg"},
                    ],
                }
            }
        }
    }
    html_doc = f"<script>window.__INITIAL_STATE__={json.dumps(state)}</script>".encode("utf-8")
    monkeypatch.setattr(
        web_mod,
        "_fetch_with_per_hop_ssrf_guard",
        lambda url, **kw: (url, "text/html", html_doc),
    )
    png_1x1 = (
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
        b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0\x00\x00\x03\x01\x01\x00"
        b"\x18\xdd\x8d\xb0\x00\x00\x00\x00IEND\xaeB`\x82"
    )
    monkeypatch.setattr(web_mod, "_download_image_bytes", lambda url, **kw: png_1x1)

    parsed = web_mod.parse_xiaohongshu_rich("https://www.xiaohongshu.com/discovery/item/demo", tmp_path)
    assert parsed is not None
    text, media, rec = parsed
    assert len(media) == 3
    assert len(rec["image_paths"]) == 3
    assert "全部 3 张原图" in text
    assert "拼成" not in text
    for item in media:
        assert (tmp_path / item.media_file).is_file()


def test_pack_outbound_items_batches_consecutive_images() -> None:
    from wechat_agent.core.session import pack_outbound_items
    from wechat_agent.types import OutboundItem

    # Single image stays kind="image"
    single = pack_outbound_items(
        (
            OutboundItem(kind="text", text="标题"),
            OutboundItem(kind="image", media_url="/wechat/agent/media/a.jpg", media_file="a.jpg"),
        )
    )
    assert [it.kind for it in single] == ["text", "image"]

    # 3 consecutive images pack into 1 image_batch command preserving order
    multi = pack_outbound_items(
        (
            OutboundItem(kind="text", text="标题"),
            OutboundItem(kind="image", media_url="/wechat/agent/media/1.jpg", media_file="1.jpg"),
            OutboundItem(kind="image", media_url="/wechat/agent/media/2.jpg", media_file="2.jpg"),
            OutboundItem(kind="image", media_url="/wechat/agent/media/3.jpg", media_file="3.jpg"),
            OutboundItem(kind="file", media_url="/wechat/agent/media/g.html", media_file="game.html"),
        )
    )
    assert [it.kind for it in multi] == ["text", "image_batch", "file"]
    payload = json.loads(multi[1].text)
    assert [x["mediaFile"] for x in payload["items"]] == ["1.jpg", "2.jpg", "3.jpg"]

    # Disabled flag keeps items unpacked
    raw = pack_outbound_items(
        (
            OutboundItem(kind="image", media_url="/wechat/agent/media/1.jpg", media_file="1.jpg"),
            OutboundItem(kind="image", media_url="/wechat/agent/media/2.jpg", media_file="2.jpg"),
        ),
        batch_images=False,
    )
    assert [it.kind for it in raw] == ["image", "image"]


def test_auto_url_emits_configurable_forward_bundle_when_enabled(tmp_path: Path, monkeypatch: Any) -> None:
    import wechat_agent.core.session as session_mod
    from wechat_agent.config import AgentConfig
    from wechat_agent.core.session import SessionRuntime
    from wechat_agent.core.tools import ToolRegistry
    from wechat_agent.storage.db import Database
    from wechat_agent.types import InboundEvent, OutboundItem

    pdir = tmp_path / "personas"
    pdir.mkdir()
    (pdir / "assistant.txt").write_text("测试人设", encoding="utf-8")

    cfg = AgentConfig(
        data_dir=tmp_path / "data",
        personas_dir=pdir,
        link_merge_forward=True,
        link_merge_forward_staging_chat="自定义中转群",
    )
    db = Database(cfg.db_path)
    rt = SessionRuntime(config=cfg, db=db, provider=_VisionCaptureProvider("ok"), registry=ToolRegistry())
    rt.set_group_enabled("g_link@chatroom", True, display_name="测试群")
    with db.transaction() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO group_settings (scope_id, conversation_id, auto_url_summary, updated_at) VALUES (?, ?, 1, 1.0)",
            ("group:g_link@chatroom", "g_link@chatroom"),
        )

    fake_media = (
        OutboundItem(kind="image", media_url="/wechat/agent/media/x1.jpg", media_file="x1.jpg"),
        OutboundItem(kind="image", media_url="/wechat/agent/media/x2.jpg", media_file="x2.jpg"),
    )
    monkeypatch.setattr(
        session_mod,
        "build_auto_url_reply",
        lambda **kw: ("📕 **小红书标题**\n正文", fake_media, {"platform": "xiaohongshu", "url": kw["url"], "text": "📕 小红书标题"}),
    )

    out = rt.handle_event(
        InboundEvent(
            event_id="ev-link-1",
            conversation_id="g_link@chatroom",
            is_group=True,
            sender_id="u1",
            sender_name="Alice",
            text="https://www.xiaohongshu.com/discovery/item/abc123",
            mentioned=False,
        )
    )
    assert out.reason == "auto_url_summary"
    assert len(out.outbound_ids) == 1
    cmd = rt.poll_next_outbound(wait_seconds=0.1)
    assert cmd is not None
    assert cmd["kind"] == "forward_bundle"
    payload = json.loads(cmd["text"])
    assert payload["text"] == "📕 小红书标题\n正文"
    assert [x["mediaFile"] for x in payload["items"]] == ["x1.jpg", "x2.jpg"]
    assert payload["stagingChat"] == "自定义中转群"
    db.close()


def test_parse_twitter_rich_downloads_video_and_falls_back_on_oversize(tmp_path: Path, monkeypatch: Any) -> None:
    import wechat_agent.tools.web as web_mod

    fx_payload = {
        "tweet": {
            "text": "Watch this demo!",
            "likes": 500,
            "retweets": 20,
            "replies": 5,
            "author": {"name": "VideoCreator", "screen_name": "vc"},
            "media": {
                "videos": [
                    {
                        "url": "https://video.twimg.com/hd_1080p.mp4",
                        "thumbnail_url": "https://pbs.twimg.com/thumb.jpg",
                        "formats": [
                            {"url": "https://video.twimg.com/hd_1080p.mp4", "bitrate": 2176000, "container": "mp4"},
                            {"url": "https://video.twimg.com/sd_480p.mp4", "bitrate": 832000, "container": "mp4"},
                        ],
                    }
                ]
            },
        }
    }
    monkeypatch.setattr(
        web_mod,
        "_fetch_with_per_hop_ssrf_guard",
        lambda url, **kw: (url, "application/json", json.dumps(fx_payload).encode("utf-8")),
    )

    tried_urls: list[str] = []

    def fake_download_video(url: str, media_dir: Path, **kw: Any) -> tuple[Path | None, str]:
        tried_urls.append(url)
        if "1080p" in url:
            return None, "too_large"
        p = media_dir / "xvid_demo.mp4"
        p.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"0" * 16384)
        return p, ""

    monkeypatch.setattr(web_mod, "_download_video_to_file", fake_download_video)
    parsed = web_mod.parse_twitter_rich(
        "https://x.com/vc/status/999888777", tmp_path, max_video_bytes=10 * 1024 * 1024
    )
    assert parsed is not None
    meta_text, outbound_media, _rec = parsed
    # Highest bitrate tried first, stepped down to 480p when 1080p was too_large!
    assert tried_urls == [
        "https://video.twimg.com/hd_1080p.mp4",
        "https://video.twimg.com/sd_480p.mp4",
    ]
    assert len(outbound_media) == 1
    assert outbound_media[0].kind == "video"
    assert outbound_media[0].media_file == "xvid_demo.mp4"
    assert "已附带 1 段推文视频" in meta_text


def test_ack_outbound_cleans_up_temp_video_file(tmp_path: Path) -> None:
    from wechat_agent.config import AgentConfig
    from wechat_agent.core.session import SessionRuntime
    from wechat_agent.core.tools import ToolRegistry
    from wechat_agent.storage.db import Database
    from wechat_agent.types import OutboundItem

    pdir = tmp_path / "personas"
    pdir.mkdir()
    (pdir / "assistant.txt").write_text("测试", encoding="utf-8")
    cfg = AgentConfig(data_dir=tmp_path / "data", personas_dir=pdir)
    cfg.media_dir.mkdir(parents=True, exist_ok=True)
    vid_file = cfg.media_dir / "xvid_temp.mp4"
    vid_file.write_bytes(b"fake-mp4-bytes")

    db = Database(cfg.db_path)
    rt = SessionRuntime(config=cfg, db=db, provider=_VisionCaptureProvider("ok"), registry=ToolRegistry())
    bundle_json = json.dumps(
        {
            "text": "标题",
            "items": [{"kind": "video", "mediaUrl": "/wechat/agent/media/xvid_temp.mp4", "mediaFile": "xvid_temp.mp4"}],
        },
        ensure_ascii=False,
    )
    with db.transaction() as conn:
        ids = rt._enqueue_outbound_in_tx(
            conn,
            conversation_id="g1@chatroom",
            items=(OutboundItem(kind="forward_bundle", text=bundle_json),),
        )
    assert vid_file.is_file()
    cmd = rt.poll_next_outbound(wait_seconds=0.1)
    assert cmd is not None and cmd["id"] == ids[0]
    assert rt.ack_outbound(ids[0], ok=True) is True
    # Temp video file MUST be auto-deleted on VPS after positive ACK
    assert not vid_file.exists()
    db.close()


def test_compress_video_for_wechat_passthrough_and_adaptive_shrink(tmp_path: Path, monkeypatch: Any) -> None:
    import wechat_agent.tools.web as web_mod

    # Case 1: H.264 video <= target_bytes passes through without calling ffmpeg
    small = tmp_path / "small.mp4"
    small.write_bytes(b"0" * (200 * 1024))
    called: list[list[str]] = []
    monkeypatch.setattr(web_mod, "_probe_video_meta", lambda p: (30.0, 1280, 720, "h264"))
    monkeypatch.setattr(web_mod.shutil, "which", lambda name: f"/usr/bin/{name}")

    def fake_run(cmd: list[str], **kw: Any) -> Any:
        called.append(cmd)
        out_p = Path(cmd[-1])
        out_p.write_bytes(b"1" * (80 * 1024))

        class _R:
            returncode = 0

        return _R()

    monkeypatch.setattr(web_mod.subprocess, "run", fake_run)
    p1, orig1, final1 = web_mod._compress_video_for_wechat(small, target_bytes=500 * 1024)
    assert p1 == small and orig1 == final1 == 200 * 1024
    assert called == []

    # Case 2: Oversized video (> target_bytes) invokes ffmpeg with adaptive bitrate + faststart + yuv420p
    big = tmp_path / "big.mp4"
    big.write_bytes(b"0" * (1200 * 1024))
    monkeypatch.setattr(web_mod, "_probe_video_meta", lambda p: (600.0, 1920, 1080, "h264"))
    p2, orig2, final2 = web_mod._compress_video_for_wechat(big, target_bytes=500 * 1024)
    assert p2 == big
    assert orig2 == 1200 * 1024
    assert final2 == 80 * 1024
    assert big.stat().st_size == 80 * 1024
    assert len(called) == 1
    cmd = called[0]
    assert "libx264" in cmd
    assert "yuv420p" in cmd
    assert "+faststart" in cmd
    assert "ultrafast" in cmd


def test_nsfw_social_link_blocked_before_media_download(tmp_path: Path, monkeypatch: Any) -> None:
    import wechat_agent.tools.web as web_mod

    web_mod.clear_url_result_cache()
    download_called = False

    def fail_if_downloaded(*a: Any, **kw: Any) -> Any:
        nonlocal download_called
        download_called = True
        raise AssertionError("NSFW link must never trigger media download!")

    monkeypatch.setattr(web_mod, "_download_video_to_file", fail_if_downloaded)
    monkeypatch.setattr(web_mod, "_download_image_bytes", fail_if_downloaded)

    # Case 1: Handle-level block before even calling FxTwitter
    res1 = web_mod.parse_twitter_rich("https://x.com/porn_demo_bot/status/1234567890", tmp_path)
    assert res1 is not None
    txt1, media1, rec1 = res1
    assert "成人/敏感内容" in txt1
    assert media1 == ()
    assert rec1.get("nsfw_blocked") is True
    assert not download_called

    # Case 2: FxTwitter `possibly_sensitive=True` flag on normal handle
    fx_sensitive = {
        "tweet": {
            "text": "Normal looking caption",
            "possibly_sensitive": True,
            "author": {"name": "SomeUser", "screen_name": "someuser"},
            "media": {"videos": [{"url": "https://video.twimg.com/v.mp4"}]},
        }
    }
    monkeypatch.setattr(
        web_mod,
        "_fetch_with_per_hop_ssrf_guard",
        lambda url, **kw: (url, "application/json", json.dumps(fx_sensitive).encode("utf-8")),
    )
    res2 = web_mod.parse_twitter_rich("https://x.com/someuser/status/9876543210", tmp_path)
    assert res2 is not None
    txt2, media2, rec2 = res2
    assert "成人/敏感内容" in txt2
    assert media2 == ()
    assert rec2.get("nsfw_blocked") is True
    assert not download_called


def test_url_cache_reuses_video_and_read_url_never_leaks_loose_video(tmp_path: Path, monkeypatch: Any) -> None:
    import wechat_agent.tools.web as web_mod
    from wechat_agent.config import AgentConfig
    from wechat_agent.core.tools import ToolContext, ToolRegistry
    from wechat_agent.memory.service import ScopedMemory
    from wechat_agent.storage.db import Database
    from wechat_agent.types import Actor, OutboundItem, Scope

    web_mod.clear_url_result_cache()
    fetch_calls = 0

    def fake_parse_twitter(url: str, media_dir: Path, **kw: Any) -> tuple[str, tuple[OutboundItem, ...], dict[str, Any]]:
        nonlocal fetch_calls
        fetch_calls += 1
        vp = media_dir / f"xvid_cached_{fetch_calls}.mp4"
        vp.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"A" * 20480)
        kf = media_dir / f"xvid_kf_{fetch_calls}.jpg"
        kf.write_bytes(b"\xff\xd8\xff\xe0" + b"B" * 2048)
        return (
            "🐦 X/Twitter | Demo\nHello\n🎬 已附带 1 段推文视频（共 1.0MB）",
            (OutboundItem(kind="video", media_url=f"/wechat/agent/media/{vp.name}", media_file=vp.name),),
            {
                "platform": "x",
                "url": url,
                "title": "X推文 - Demo",
                "text": "🐦 X/Twitter | Demo\nHello",
                "image_paths": [str(kf)],
                "keyframe_sheet": str(kf),
            },
        )

    monkeypatch.setattr(web_mod, "parse_twitter_rich", fake_parse_twitter)
    prov = _VisionCaptureProvider("关键帧总结：画面是一个演示视频")

    # 1st call downloads & caches
    t1, m1, _ = web_mod.build_auto_url_reply(
        provider=prov,
        url="https://x.com/demo/status/555666777?s=19",
        media_dir=tmp_path,
    )
    assert fetch_calls == 1 and len(m1) == 1 and m1[0].kind == "video"
    # Simulate ACK deleting the first delivery file
    (tmp_path / m1[0].media_file).unlink()

    # 2nd call with different tracking query hits cache & materializes fresh hardlink
    t2, m2, _ = web_mod.build_auto_url_reply(
        provider=prov,
        url="https://twitter.com/demo/status/555666777?s=20&t=abc",
        media_dir=tmp_path,
    )
    assert fetch_calls == 1
    assert t2 == t1
    assert len(m2) == 1 and (tmp_path / m2[0].media_file).is_file()

    # Calling read_url on the same link reuses cached keyframes via Vision and NEVER emits loose video
    cfg = AgentConfig(data_dir=tmp_path / "data")
    db = Database(cfg.db_path)
    scope = Scope(scope_type="group", scope_id="group:g1@chatroom", conversation_id="g1@chatroom", context_version=1)
    ctx = ToolContext(
        scope=scope,
        actor=Actor(kind="user", user_id="u1", display_name="Tester"),
        db=db,
        memory=ScopedMemory(db, scope),
        registry=ToolRegistry(),
        source="llm_tool",
        provider=prov,
        config=cfg,
    )
    res = web_mod._h_url_summary(ctx, {"url": "https://x.com/demo/status/555666777?s=99"})
    assert res.ok is True
    assert res.data.get("cache_hit") is True
    assert res.outbound_media == ()
    assert "关键帧总结" in res.display_text
    db.close()


def test_auto_url_async_nonblocking_and_scope_dedup(tmp_path: Path, monkeypatch: Any) -> None:
    import threading
    import wechat_agent.core.session as session_mod
    from wechat_agent.config import AgentConfig
    from wechat_agent.core.session import SessionRuntime
    from wechat_agent.core.tools import ToolRegistry
    from wechat_agent.storage.db import Database
    from wechat_agent.types import InboundEvent, OutboundItem

    pdir = tmp_path / "personas"
    pdir.mkdir()
    (pdir / "assistant.txt").write_text("测试人设", encoding="utf-8")

    cfg = AgentConfig(
        data_dir=tmp_path / "data",
        personas_dir=pdir,
        auto_url_async=True,
        link_merge_forward=True,
        group_cooldown_s=0.0,
    )
    db = Database(cfg.db_path)
    rt = SessionRuntime(config=cfg, db=db, provider=_VisionCaptureProvider("秒回聊天！"), registry=ToolRegistry())
    rt.set_group_enabled("g_async@chatroom", True, display_name="异步测试群")
    with db.transaction() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO group_settings (scope_id, conversation_id, auto_url_summary, updated_at) VALUES (?, ?, 1, 1.0)",
            ("group:g_async@chatroom", "g_async@chatroom"),
        )

    gate = threading.Event()
    started = threading.Event()
    call_count = 0

    def slow_auto_url(**kw: Any) -> tuple[str, tuple[OutboundItem, ...], dict[str, Any]]:
        nonlocal call_count
        call_count += 1
        started.set()
        gate.wait(timeout=5.0)
        return (
            "🐦 慢视频文案",
            (OutboundItem(kind="video", media_url="/wechat/agent/media/v.mp4", media_file="v.mp4"),),
            {"platform": "x", "url": kw["url"], "text": "🐦 慢视频文案", "image_paths": []},
        )

    monkeypatch.setattr(session_mod, "build_auto_url_reply", slow_auto_url)

    # 1. Dispatch slow URL -> returns immediately without blocking!
    o1 = rt.handle_event(
        InboundEvent(
            event_id="ev-async-1",
            conversation_id="g_async@chatroom",
            is_group=True,
            sender_id="u1",
            sender_name="Alice",
            text="https://x.com/user/status/1122334455?s=19",
            mentioned=False,
        )
    )
    assert o1.reason == "auto_url_async_dispatched"
    assert started.wait(timeout=2.0)

    # 2. Posting the exact same URL (different tracking params) while in-flight is deduplicated immediately!
    o_dup = rt.handle_event(
        InboundEvent(
            event_id="ev-async-dup",
            conversation_id="g_async@chatroom",
            is_group=True,
            sender_id="u2",
            sender_name="Bob",
            text="https://twitter.com/user/status/1122334455?s=20",
            mentioned=False,
        )
    )
    assert o_dup.reason == "auto_url_duplicate_skipped"

    # 3. Normal @mention chat replies IMMEDIATELY even while the video download is still blocked on `gate`!
    o_chat = rt.handle_event(
        InboundEvent(
            event_id="ev-async-chat",
            conversation_id="g_async@chatroom",
            is_group=True,
            sender_id="u3",
            sender_name="Carol",
            text="@bot 在吗",
            mentioned=True,
        )
    )
    assert o_chat.reply_text == "秒回聊天！"

    # 4. Release slow video job -> forward_bundle lands cleanly on outbound queue
    gate.set()
    rt.wait_for_inflight(timeout_s=5.0)
    assert call_count == 1
    cmds = []
    for _ in range(3):
        c = rt.poll_next_outbound(wait_seconds=0.1)
        if c is None:
            break
        cmds.append(c)
    assert any(c["kind"] == "forward_bundle" for c in cmds)
    db.close()


def test_extract_video_keyframes_grid_stitches_real_sheet(tmp_path: Path, monkeypatch: Any) -> None:
    import inspect
    import wechat_agent.tools.web as web_mod

    vid = tmp_path / "sample.mp4"
    vid.write_bytes(b"fake-video-bytes")
    # Valid 1x1 PNG padded >512B to exercise the keyframe pipeline without requiring Pillow in minimal test venvs
    png_1x1 = (
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
        b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0\x00\x00\x03\x01\x01\x00"
        b"\x18\xdd\x8d\xb0\x00\x00\x00\x00IEND\xaeB`\x82"
    ) + (b"\x00" * 600)

    monkeypatch.setattr(web_mod.shutil, "which", lambda name: f"/usr/bin/{name}")

    class _Proc:
        returncode = 0
        stdout = png_1x1

    monkeypatch.setattr(web_mod.subprocess, "run", lambda cmd, **kw: _Proc())

    # Spy on _stitch_images_to_sheets and bind against its real signature so mismatched kwargs always fail!
    real_sig = inspect.signature(web_mod._stitch_images_to_sheets)
    captured_calls: list[Any] = []

    def spy_stitch(*a: Any, **kw: Any) -> list[Path]:
        bound = real_sig.bind(*a, **kw)
        captured_calls.append(bound.arguments)
        out = Path(bound.arguments["output_dir"]) / f"{bound.arguments['prefix']}_1.jpg"
        out.write_bytes(b"\xff\xd8\xff\xe0" + b"0" * 512)
        return [out]

    monkeypatch.setattr(web_mod, "_stitch_images_to_sheets", spy_stitch)
    sheet = web_mod._extract_video_keyframes_grid(vid, tmp_path, duration=30.0, num_frames=6)
    assert sheet is not None and sheet.is_file()
    assert len(captured_calls) == 1
    assert len(captured_calls[0]["raw_images"]) == 6


def test_group_multi_image_replies_auto_merge_forward(tmp_path: Path) -> None:
    from wechat_agent.config import AgentConfig
    from wechat_agent.core.session import SessionRuntime, bundle_group_multi_media
    from wechat_agent.core.tools import ToolRegistry
    from wechat_agent.storage.db import Database
    from wechat_agent.types import OutboundItem

    # 1. Single image stays direct kind="image" (never wrapped in a chat record)
    single = bundle_group_multi_media(
        (
            OutboundItem(kind="text", text="画好啦"),
            OutboundItem(kind="image", media_url="/wechat/agent/media/only1.png", media_file="only1.png"),
        ),
        enabled=True,
        staging_chat="文件传输助手",
    )
    assert [it.kind for it in single] == ["text", "image"]

    # 2. 2+ images + text pack into ONE forward_bundle while preserving separate file attachments
    multi = bundle_group_multi_media(
        (
            OutboundItem(kind="text", text="3 张图来啦"),
            OutboundItem(kind="image", media_url="/wechat/agent/media/p1.png", media_file="p1.png"),
            OutboundItem(kind="image", media_url="/wechat/agent/media/p2.png", media_file="p2.png"),
            OutboundItem(kind="image", media_url="/wechat/agent/media/p3.png", media_file="p3.png"),
            OutboundItem(kind="file", media_url="/wechat/agent/media/data.csv", media_file="data.csv"),
        ),
        enabled=True,
        staging_chat="自定义中转",
    )
    assert [it.kind for it in multi] == ["forward_bundle", "file"]
    payload = json.loads(multi[0].text)
    assert payload["text"] == "3 张图来啦"
    assert [x["mediaFile"] for x in payload["items"]] == ["p1.png", "p2.png", "p3.png"]
    assert payload["stagingChat"] == "自定义中转"

    # 3. SessionRuntime._enqueue_outbound_in_tx auto-bundles for groups, keeps image_batch for DMs
    pdir = tmp_path / "personas"
    pdir.mkdir()
    (pdir / "assistant.txt").write_text("测试", encoding="utf-8")
    cfg = AgentConfig(
        data_dir=tmp_path / "data",
        personas_dir=pdir,
        link_merge_forward=True,
        link_merge_forward_staging_chat="中转站",
    )
    db = Database(cfg.db_path)
    rt = SessionRuntime(config=cfg, db=db, provider=_VisionCaptureProvider("ok"), registry=ToolRegistry())
    items = (
        OutboundItem(kind="text", text="沙箱生成了 2 张图"),
        OutboundItem(kind="image", media_url="/wechat/agent/media/s1.png", media_file="s1.png"),
        OutboundItem(kind="image", media_url="/wechat/agent/media/s2.png", media_file="s2.png"),
    )
    with db.transaction() as conn:
        g_ids = rt._enqueue_outbound_in_tx(conn, conversation_id="g_multi@chatroom", items=items)
        dm_ids = rt._enqueue_outbound_in_tx(conn, conversation_id="u_dm_user", items=items)
    assert len(g_ids) == 1
    assert len(dm_ids) == 2  # text + image_batch in DM
    cmd_g = rt.poll_next_outbound(wait_seconds=0.1)
    assert cmd_g is not None and cmd_g["kind"] == "forward_bundle"
    assert json.loads(cmd_g["text"])["stagingChat"] == "中转站"
    cmd_dm1 = rt.poll_next_outbound(wait_seconds=0.1)
    cmd_dm2 = rt.poll_next_outbound(wait_seconds=0.1)
    assert cmd_dm1 is not None and cmd_dm1["kind"] == "text"
    assert cmd_dm2 is not None and cmd_dm2["kind"] == "image_batch"
    db.close()


def test_auto_url_persistent_dedup_across_restart_shortlinks_and_bare_mention(
    tmp_path: Path, monkeypatch: Any
) -> None:
    import wechat_agent.core.session as session_mod
    import wechat_agent.tools.web as web_mod
    from wechat_agent.config import AgentConfig
    from wechat_agent.core.session import SessionRuntime
    from wechat_agent.core.tools import ToolRegistry
    from wechat_agent.storage.db import Database
    from wechat_agent.types import InboundEvent, OutboundItem

    # Expanded NSFW guard check
    assert web_mod._is_nsfw_social_content(text="访谈视频 #换妻 #sm") is True

    pdir = tmp_path / "personas"
    pdir.mkdir()
    (pdir / "assistant.txt").write_text("测试人设", encoding="utf-8")

    cfg = AgentConfig(
        data_dir=tmp_path / "data",
        personas_dir=pdir,
        auto_url_async=False,
        auto_url_dedup_window_s=1800.0,
        group_cooldown_s=0.0,
    )
    db = Database(cfg.db_path)
    rt1 = SessionRuntime(config=cfg, db=db, provider=_VisionCaptureProvider("总结回答"), registry=ToolRegistry())
    rt1._self_nick = "测试助手"
    rt1.set_group_enabled("g_dedup@chatroom", True, display_name="去重测试群")
    with db.transaction() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO group_settings (scope_id, conversation_id, auto_url_summary, updated_at) VALUES (?, ?, 1, 1.0)",
            ("group:g_dedup@chatroom", "g_dedup@chatroom"),
        )

    def fake_build(**kw: Any) -> tuple[str, tuple[OutboundItem, ...], dict[str, Any]]:
        return (
            "📕 小红书测试帖",
            (),
            {
                "platform": "xiaohongshu",
                "url": "https://www.xiaohongshu.com/discovery/item/abcdef1234567890abcdef12",
                "text": "📕 小红书测试帖",
                "image_paths": [],
            },
        )

    monkeypatch.setattr(session_mod, "build_auto_url_reply", fake_build)

    # 1. First share via shortlink A -> sent
    o1 = rt1.handle_event(
        InboundEvent(
            event_id="ev-u-1",
            conversation_id="g_dedup@chatroom",
            is_group=True,
            sender_id="u1",
            sender_name="Alice",
            text="http://xhslink.com/o/shortAAA",
            mentioned=False,
        )
    )
    assert o1.reason == "auto_url_summary" and len(o1.outbound_ids) == 1

    # 2. Different shortlink B resolving to the SAME canonical note_id -> skipped!
    o2 = rt1.handle_event(
        InboundEvent(
            event_id="ev-u-2",
            conversation_id="g_dedup@chatroom",
            is_group=True,
            sender_id="u2",
            sender_name="Bob",
            text="http://xhslink.com/o/shortBBB",
            mentioned=False,
        )
    )
    assert o2.reason == "auto_url_duplicate_skipped" and o2.outbound_ids == ()

    # 3. Simulate full service restart (brand-new SessionRuntime on same SQLite DB):
    #    re-sending shortlink A or bare `@bot <shortlink A>` is STILL skipped!
    rt2 = SessionRuntime(config=cfg, db=db, provider=_VisionCaptureProvider("总结回答"), registry=ToolRegistry())
    rt2._self_nick = "测试助手"
    o3 = rt2.handle_event(
        InboundEvent(
            event_id="ev-u-3",
            conversation_id="g_dedup@chatroom",
            is_group=True,
            sender_id="u3",
            sender_name="Carol",
            text="http://xhslink.com/o/shortAAA",
            mentioned=False,
        )
    )
    assert o3.reason == "auto_url_duplicate_skipped" and o3.outbound_ids == ()

    o4 = rt2.handle_event(
        InboundEvent(
            event_id="ev-u-4",
            conversation_id="g_dedup@chatroom",
            is_group=True,
            sender_id="u3",
            sender_name="Carol",
            text="@测试助手 http://xhslink.com/o/shortAAA",
            mentioned=True,
        )
    )
    assert o4.reason == "auto_url_duplicate_skipped" and o4.outbound_ids == ()

    # 4. Explicit question with the same URL (`@bot 总结一下 <url>`) STILL reaches the LLM!
    o5 = rt2.handle_event(
        InboundEvent(
            event_id="ev-u-5",
            conversation_id="g_dedup@chatroom",
            is_group=True,
            sender_id="u3",
            sender_name="Carol",
            text="@测试助手 总结一下 http://xhslink.com/o/shortAAA",
            mentioned=True,
        )
    )
    assert o5.reply_text == "总结回答"
    db.close()


def test_bilibili_sensitive_content_blocked_before_media_download_and_persists_restart(
    tmp_path: Path, monkeypatch: Any
) -> None:
    import wechat_agent.tools.web as web_mod

    web_mod.clear_url_result_cache()
    fetched_urls: list[str] = []
    sensitive_phrase = "合成成人内容标题"
    payload = {
        "data": {
            "title": sensitive_phrase,
            "desc": "未标记敏感简介",
            "owner": {"name": "合成UP主"},
            "stat": {"view": 1, "like": 2, "coin": 3, "favorite": 4},
            "pic": "https://cdn.example.com/bili_cover.jpg",
            "cid": 12345,
            "duration": 30,
        }
    }

    def fake_fetch(url: str, **kw: Any) -> tuple[str, str, bytes]:
        fetched_urls.append(url)
        assert "playurl" not in url and "bili_cover" not in url
        return url, "application/json", json.dumps(payload).encode("utf-8")

    def fail_media(*a: Any, **kw: Any) -> Any:
        raise AssertionError("blocked bilibili link must not download media")

    monkeypatch.setattr(web_mod, "_fetch_with_per_hop_ssrf_guard", fake_fetch)
    monkeypatch.setattr(web_mod, "_download_video_to_file", fail_media)
    monkeypatch.setattr(web_mod, "_download_image_bytes", fail_media)

    parsed = web_mod.parse_bilibili_rich("https://www.bilibili.com/video/BV1aa411c7mD", tmp_path)
    assert parsed is not None
    text, media, rec = parsed
    assert web_mod._NSFW_BLOCK_MESSAGE in text
    assert sensitive_phrase not in text
    assert sensitive_phrase not in json.dumps(rec, ensure_ascii=False)
    assert media == ()
    assert rec.get("nsfw_blocked") is True
    assert not any("playurl" in u for u in fetched_urls)
    assert not (tmp_path / ".url_blocked_cache.json").exists()

    # Cross-restart persistence lives in scope-isolated DB state, not the public media directory.
    from wechat_agent.config import AgentConfig
    from wechat_agent.storage.db import Database

    cfg = AgentConfig(data_dir=tmp_path / "data")
    cfg.media_dir.mkdir(parents=True, exist_ok=True)
    bili_url = "https://www.bilibili.com/video/BV1aa411c7mD"
    web_mod.clear_url_result_cache()
    db = Database(cfg.db_path)
    t1, m1, r1 = web_mod.build_auto_url_reply(
        provider=_VisionCaptureProvider("不应调用"),
        url=bili_url,
        media_dir=cfg.media_dir,
        db=db,
        scope_id="group:synth-bili-31",
    )
    assert web_mod._NSFW_BLOCK_MESSAGE in t1 and m1 == () and r1 and r1.get("nsfw_blocked") is True
    db.close()
    web_mod.clear_url_result_cache()
    db2 = Database(cfg.db_path)
    monkeypatch.setattr(
        web_mod,
        "_fetch_with_per_hop_ssrf_guard",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("must use persisted blocked state")),
    )
    t2, m2, r2 = web_mod.build_auto_url_reply(
        provider=_VisionCaptureProvider("不应调用"),
        url=bili_url,
        media_dir=cfg.media_dir,
        db=db2,
        scope_id="group:synth-bili-31",
    )
    assert web_mod._NSFW_BLOCK_MESSAGE in t2 and m2 == () and r2 and r2.get("nsfw_blocked") is True
    assert not any(p.name == ".url_blocked_cache.json" for p in cfg.media_dir.iterdir())
    db2.close()


def test_x_unmarked_adult_text_with_media_blocked_before_download(
    tmp_path: Path, monkeypatch: Any
) -> None:
    import wechat_agent.tools.web as web_mod

    web_mod.clear_url_result_cache()
    sensitive_phrase = "合成未标记成人内容与福利视频"
    fx_payload = {
        "tweet": {
            "text": sensitive_phrase,
            "possibly_sensitive": False,
            "author": {"name": "Synthetic User", "screen_name": "synth_user_31"},
            "media": {
                "photos": [{"url": "https://cdn.example.com/x_photo.jpg"}],
                "videos": [{
                    "url": "https://video.example.com/x_clip.mp4",
                    "thumbnail_url": "https://cdn.example.com/x_thumb.jpg",
                    "formats": [{"url": "https://video.example.com/x_clip.mp4", "container": "mp4"}],
                }],
            },
        }
    }
    monkeypatch.setattr(
        web_mod,
        "_fetch_with_per_hop_ssrf_guard",
        lambda url, **kw: (url, "application/json", json.dumps(fx_payload).encode("utf-8")),
    )

    def fail_media(*a: Any, **kw: Any) -> Any:
        raise AssertionError("unmarked adult X post must not download media")

    monkeypatch.setattr(web_mod, "_download_video_to_file", fail_media)
    monkeypatch.setattr(web_mod, "_download_image_bytes", fail_media)

    parsed = web_mod.parse_twitter_rich("https://x.com/synth_user_31/status/1234567890123", tmp_path)
    assert parsed is not None
    text, media, rec = parsed
    assert web_mod._NSFW_BLOCK_MESSAGE in text
    assert sensitive_phrase not in text
    assert sensitive_phrase not in json.dumps(rec, ensure_ascii=False)
    assert media == ()
    assert rec.get("nsfw_blocked") is True


def test_generic_web_sensitive_page_blocked_before_model_and_persists_recent_share(
    tmp_path: Path, monkeypatch: Any
) -> None:
    import wechat_agent.tools.web as web_mod
    from wechat_agent.config import AgentConfig
    from wechat_agent.core.tools import ToolContext, ToolRegistry
    from wechat_agent.memory.service import ScopedMemory
    from wechat_agent.storage.db import Database
    from wechat_agent.types import Actor, Scope

    web_mod.clear_url_result_cache()
    sensitive_phrase = "合成成人内容网页正文"
    sensitive_url = "https://example.com/posts/synth-31-sensitive"
    monkeypatch.setattr(
        web_mod,
        "fetch_url_text",
        lambda url, **kw: {
            "url": url,
            "title": "合成页面标题",
            "content": sensitive_phrase,
            "image_urls": ["https://cdn.example.com/sensitive_pic.jpg"],
        },
    )
    monkeypatch.setattr(
        web_mod,
        "_download_image_bytes",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("blocked page must not download images")),
    )

    cfg = AgentConfig(data_dir=tmp_path / "data")
    cfg.media_dir.mkdir(parents=True, exist_ok=True)
    db = Database(cfg.db_path)
    scope = Scope(scope_type="group", scope_id="group:synth-group-31", conversation_id="synth-group-31", context_version=1)
    prov = _VisionCaptureProvider("模型不应被调用")
    ctx = ToolContext(
        scope=scope,
        actor=Actor(kind="user", user_id="u_synth_31", display_name="Tester"),
        db=db,
        memory=ScopedMemory(db, scope),
        registry=ToolRegistry(),
        source="llm_tool",
        provider=prov,
        config=cfg,
    )
    res = web_mod._h_url_summary(ctx, {"url": sensitive_url})
    assert res.ok is True
    assert web_mod._NSFW_BLOCK_MESSAGE in res.display_text
    assert sensitive_phrase not in res.display_text
    assert res.data.get("nsfw_blocked") is True
    assert prov.calls == []
    assert not (cfg.media_dir / ".url_blocked_cache.json").exists()

    # Restart: brand-new DB connection + cleared in-memory cache; direct URL + recent-share summary stay blocked.
    db.close()
    web_mod.clear_url_result_cache()
    fetch_calls = 0

    def fail_fetch(url: str, **kw: Any) -> dict[str, Any]:
        nonlocal fetch_calls
        fetch_calls += 1
        raise AssertionError("persisted blocked URL must not be fetched again")

    monkeypatch.setattr(web_mod, "fetch_url_text", fail_fetch)
    db2 = Database(cfg.db_path)
    prov2 = _VisionCaptureProvider("模型不应被调用")
    ctx2 = ToolContext(
        scope=Scope(scope_type="group", scope_id="group:synth-group-31", conversation_id="synth-group-31", context_version=1),
        actor=Actor(kind="user", user_id="u_synth_31", display_name="Tester"),
        db=db2,
        memory=ScopedMemory(db2, Scope(scope_type="group", scope_id="group:synth-group-31", conversation_id="synth-group-31", context_version=1)),
        registry=ToolRegistry(),
        source="llm_tool",
        provider=prov2,
        config=cfg,
    )
    rec = web_mod.load_last_share(db2, "group:synth-group-31")
    assert rec is not None and rec.get("nsfw_blocked") is True
    res_direct = web_mod._h_url_summary(ctx2, {"url": sensitive_url})
    assert res_direct.ok is True and web_mod._NSFW_BLOCK_MESSAGE in res_direct.display_text
    assert fetch_calls == 0
    res2 = web_mod._h_summarize_recent_share(ctx2, {})
    assert res2.ok is True
    assert web_mod._NSFW_BLOCK_MESSAGE in res2.display_text
    assert prov2.calls == []
    db2.close()

    # Scope isolation: another group must not inherit group A's blocked URL marker.
    web_mod.clear_url_result_cache()
    monkeypatch.setattr(
        web_mod,
        "fetch_url_text",
        lambda url, **kw: {"url": url, "title": "普通页面", "content": "正常正文", "image_urls": []},
    )
    db3 = Database(cfg.db_path)
    scope_b = Scope(
        scope_type="group",
        scope_id="group:synth-group-31-b",
        conversation_id="synth-group-31-b",
        context_version=1,
    )
    prov3 = _VisionCaptureProvider("正常摘要")
    ctx3 = ToolContext(
        scope=scope_b,
        actor=Actor(kind="user", user_id="u_synth_31b", display_name="TesterB"),
        db=db3,
        memory=ScopedMemory(db3, scope_b),
        registry=ToolRegistry(),
        source="llm_tool",
        provider=prov3,
        config=cfg,
    )
    res3 = web_mod._h_url_summary(ctx3, {"url": sensitive_url})
    assert res3.ok is True
    assert not res3.data.get("nsfw_blocked")
    assert "正常摘要" in res3.display_text
    db3.close()


def test_allowed_external_text_neutralizes_at_mentions(tmp_path: Path, monkeypatch: Any) -> None:
    import wechat_agent.tools.web as web_mod

    web_mod.clear_url_result_cache()
    fx_payload = {
        "tweet": {
            "text": "Hello @synth_member_31 and @second_member_31",
            "author": {"name": "Synthetic User", "screen_name": "synth_user_31"},
        }
    }
    monkeypatch.setattr(
        web_mod,
        "_fetch_with_per_hop_ssrf_guard",
        lambda url, **kw: (url, "application/json", json.dumps(fx_payload).encode("utf-8")),
    )
    parsed = web_mod.parse_twitter_rich("https://x.com/synth_user_31/status/2223334445556", tmp_path)
    assert parsed is not None
    text, _media, rec = parsed
    assert "@synth_member_31" not in text
    assert "@second_member_31" not in text
    assert "＠synth_member_31" in text
    assert "＠synth_member_31" in rec["text"]

    # Generic web summary also neutralizes mention forms in model-rendered output.
    web_mod.clear_url_result_cache()
    monkeypatch.setattr(
        web_mod,
        "fetch_url_text",
        lambda url, **kw: {
            "url": url,
            "title": "合成普通网页",
            "content": "普通正文内容",
            "image_urls": [],
        },
    )
    prov = _VisionCaptureProvider("摘要：请联系 @synth_member_31 查看")
    summary = web_mod.summarize_url(prov, "https://example.com/posts/synth-31-normal", media_dir=tmp_path)
    assert "@synth_member_31" not in summary
    assert "＠synth_member_31" in summary
    assert "合成普通网页" in summary


def test_sensitive_gate_handles_ascii_boundaries_and_avoids_overblocking() -> None:
    import wechat_agent.tools.web as web_mod

    assert web_mod._is_nsfw_social_content(text="合成porn视频") is True
    assert web_mod._is_nsfw_social_content(text="合成nsfw内容") is True
    assert web_mod._is_nsfw_social_content(text="合成成人内容") is True
    assert web_mod._is_nsfw_social_content(text="sex education course") is False
    assert web_mod._is_nsfw_social_content(text="无遮挡海景房与普通介绍") is False
    assert web_mod._is_nsfw_social_content(text="大尺度改革方案") is False


def test_vision_summary_mentions_are_neutralized() -> None:
    import wechat_agent.tools.web as web_mod

    prov = _VisionCaptureProvider("图文总结：请联系 @synth_member_31 查看")
    summary, attached = web_mod._vision_summarize_share(
        prov, {"text": "普通分享正文", "image_paths": []}
    )
    assert attached == 0
    assert "@synth_member_31" not in summary
    assert "＠synth_member_31" in summary
