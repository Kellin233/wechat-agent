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
        lambda **kw: ("📕 小红书标题\n正文", fake_media, {"platform": "xiaohongshu", "url": kw["url"], "text": "📕 小红书标题"}),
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
    assert "veryfast" in cmd
