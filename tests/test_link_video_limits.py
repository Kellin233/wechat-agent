"""Exercise link cards offline, including the case where FFmpeg cannot shrink a clip."""
import json
from dataclasses import replace
from unittest.mock import Mock

import pytest

from test_self_nick_suffix_mention import GROUP_ID, _event, _make_runtime
from wechat_agent.config import AgentConfig
from wechat_agent.tools import web

MB = 1024 * 1024


@pytest.mark.parametrize(("setting", "effective"), [("0", 1), ("250", 200)])
def test_env_bounds(tmp_path, monkeypatch, setting, effective):
    monkeypatch.setenv("AGENT_VIDEO_SEND_MAX_MB", setting)
    assert AgentConfig.from_env(tmp_path / "missing").video_send_max_mb == effective


def test_session_reads_video_send_limit(tmp_path, monkeypatch):
    monkeypatch.delenv("AGENT_VIDEO_SEND_MAX_MB", raising=False)
    assert AgentConfig.from_env(tmp_path / "missing").video_send_max_mb == 24
    monkeypatch.setenv("AGENT_VIDEO_SEND_MAX_MB", "50")
    cfg = AgentConfig.from_env(tmp_path / "missing")
    rt, *_ = _make_runtime(tmp_path)
    rt.config = replace(rt.config, video_send_max_mb=cfg.video_send_max_mb)
    build = Mock(return_value=("卡片", (), None))
    monkeypatch.setattr("wechat_agent.core.session.build_auto_url_reply", build)
    try:
        with rt.db.transaction() as conn:
            conn.execute("INSERT OR REPLACE INTO group_settings "
                         "(scope_id, conversation_id, auto_url_summary, updated_at) VALUES (?,?,1,1)",
                         ("group:" + GROUP_ID, GROUP_ID))
        rt.handle_event(_event("limit", "https://example.org/news", mentioned=False))
        assert build.call_args.kwargs["video_send_max_bytes"] == 50 * MB
    finally:
        rt.db.close()


@pytest.mark.parametrize("target", [0, 14, 80])
@pytest.mark.parametrize("extra", [0, 1])
def test_send_cap_applies_even_when_compression_disabled_or_failed(tmp_path, monkeypatch, target, extra):
    monkeypatch.setattr(web, "_probe_video_meta", lambda _: (10, 1280, 720, "h264"))
    monkeypatch.setattr(web, "_extract_video_keyframes_grid", lambda *a, **kw: None)
    monkeypatch.setattr(web.shutil, "which", lambda name: None)
    path = tmp_path / "sample.mp4"
    with path.open("wb") as f:
        f.truncate(50 * MB + extra)
    result, _, _, _, status, _ = web._prepare_video_for_delivery(
        path, tmp_path, target_bytes=target * MB, hard_max_bytes=50 * MB
    )
    assert status == ("too_large_after_compress" if extra else "")
    assert result == (None if extra else path)
    assert path.exists() == (extra == 0)


def test_compression_uses_the_smaller_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(web, "_probe_video_meta", lambda _: (10, 1280, 720, "h264"))
    monkeypatch.setattr(web, "_extract_video_keyframes_grid", lambda *a, **kw: None)
    path = tmp_path / "sample.mp4"
    with path.open("wb") as f:
        f.truncate(40 * MB)
    compress = Mock(return_value=(path, 40 * MB, 20 * MB))
    monkeypatch.setattr(web, "_compress_video_for_wechat", compress)
    result, _, _, _, status, _ = web._prepare_video_for_delivery(
        path, tmp_path, target_bytes=60 * MB, hard_max_bytes=25 * MB
    )
    compress.assert_called_once_with(path, target_bytes=25 * MB)
    assert result == path and not status


@pytest.mark.parametrize("url", [
    "https://x.com/demo/status/12345",
    "https://www.bilibili.com/video/BV1aa411c7mD",
    "https://www.xiaohongshu.com/explore/demo",
])
def test_video_limits_apply_to_each_platform_and_cache(tmp_path, monkeypatch, url):
    clip = "https://example.org/demo.mp4"
    def fetch(u, **kwargs):
        if "xiaohongshu" in u:
            stream = {"h264": [{"masterUrl": clip}]}
            note = {"type": "video", "video": {"media": {"stream": stream}}}
            state = {"noteData": {"data": {"noteData": note}}}
            return u, "text/html", ("window.__INITIAL_STATE__=" + json.dumps(state) + "</script>").encode()
        if "bilibili" in u:
            body = {"data": {"cid": 1, "duration": 12, "durl": [{"url": clip}]}}
        else:
            body = {"tweet": {"text": "demo", "media": {"videos": [{"url": clip}]}}}
        return u, "application/json", json.dumps(body).encode()

    sizes = []
    def download(u, directory, **kw):
        sizes.append(kw["max_bytes"])
        path = directory / f"clip{len(sizes)}.mp4"
        with path.open("wb") as f:
            f.truncate(25 * MB)
        return path, ""

    monkeypatch.setattr(web, "_fetch_with_per_hop_ssrf_guard", fetch)
    monkeypatch.setattr(web, "_download_video_to_file", download)
    monkeypatch.setattr(web, "_probe_video_meta", lambda _: (12, 1280, 720, "h264"))
    monkeypatch.setattr(web, "_extract_video_keyframes_grid", lambda *a, **kw: None)
    monkeypatch.setattr(web.shutil, "which", lambda name: None)
    def card(cap):
        return web.build_auto_url_reply(provider=Mock(), url=url, media_dir=tmp_path,
                                        max_video_bytes=200 * MB, video_target_bytes=14 * MB,
                                        video_send_max_bytes=cap * MB)

    web.clear_url_result_cache()
    try:
        assert [it.kind for it in card(50)[1]] == ["video"]
        assert [it.kind for it in card(50)[1]] == ["video"]
        text, items, _ = card(24)
        assert not items and "24MB" in text and "200MB" not in text
        assert sizes == [200 * MB, 200 * MB]
    finally:
        web.clear_url_result_cache()


@pytest.mark.parametrize(("limit", "duration", "expected"), [(60, 61, "too_long"), (60, 60, ""), (0, 800, "")])
@pytest.mark.parametrize("target", [0, 30 * MB])
def test_probed_duration_also_applies_to_small_clips(tmp_path, monkeypatch, limit, duration, expected, target):
    path = tmp_path / "small.mp4"
    path.write_bytes(b"video")
    monkeypatch.setattr(web, "_probe_video_meta", lambda _: (duration, 1280, 720, "h264"))
    monkeypatch.setattr(web, "_extract_video_keyframes_grid", lambda *a, **kw: None)
    result = web._prepare_video_for_delivery(path, tmp_path, target_bytes=target, max_duration_s=limit)
    assert result[4] == expected
    assert path.is_file() == (not expected)


def test_running_session_reloads_all_limits_from_a_second_connection(tmp_path, monkeypatch):
    from scripts.local_console import VideoPanel
    rt, *_ = _make_runtime(tmp_path)
    panel = VideoPanel(rt.config)
    build = Mock(return_value=("卡片", (), None))
    monkeypatch.setattr("wechat_agent.core.session.build_auto_url_reply", build)
    try:
        with rt.db.transaction() as conn:
            conn.execute("INSERT OR REPLACE INTO group_settings "
                         "(scope_id, conversation_id, auto_url_summary, updated_at) VALUES (?,?,1,1)",
                         ("group:" + GROUP_ID, GROUP_ID))
        def send(i):
            rt.handle_event(_event(str(i), f"https://example.org/news/{i}", mentioned=False))
            assert build.call_count == i
            return build.call_args.kwargs
        before = send(1)
        limits = dict(max_video_mb=200, video_target_mb=30, video_send_max_mb=50,
                      video_max_duration_s=0, bilibili_video_max_duration_s=900)
        panel.dispatch("video", {"limits": limits})
        after = send(2)
        assert after["max_video_bytes"] == 200 * MB
        assert after["video_target_bytes"] == 30 * MB
        assert after["video_send_max_bytes"] == 50 * MB
        assert after["max_video_duration_s"] == 0
        assert after["bilibili_max_duration_s"] == 900
        VideoPanel(rt.config).dispatch("video", {"reset": True})
        assert send(3)["bilibili_max_duration_s"] == before["bilibili_max_duration_s"] == 300
    finally:
        rt.db.close()


@pytest.mark.parametrize(("duration", "allow"), [(692, True), (1379, False)])
def test_bilibili_duration_change_invalidates_cached_card(tmp_path, monkeypatch, duration, allow):
    url = "https://www.bilibili.com/video/BV1aa411c7mD"
    def fetch(u, **kwargs):
        data = {"cid": 1, "duration": duration, "durl": [{"url": "https://example.org/demo.mp4"}]}
        return u, "application/json", json.dumps({"data": data}).encode()

    def download(*args, **kwargs):
        path = tmp_path / "demo.mp4"
        path.write_bytes(b"video")
        return path, ""

    monkeypatch.setattr(web, "_fetch_with_per_hop_ssrf_guard", fetch)
    monkeypatch.setattr(web, "_download_video_to_file", download)
    monkeypatch.setattr(web, "_probe_video_meta", lambda _: (duration, 1280, 720, "h264"))
    monkeypatch.setattr(web, "_extract_video_keyframes_grid", lambda *a, **kw: None)

    def attached(limit):
        _, items, _ = web.build_auto_url_reply(provider=Mock(), url=url, media_dir=tmp_path,
                                                bilibili_max_duration_s=limit)
        return any(i.kind == "video" for i in items)

    web.clear_url_result_cache()
    try:
        assert not attached(300)
        assert attached(900) is allow
        assert attached(0)
        assert not attached(300)
    finally:
        web.clear_url_result_cache()
