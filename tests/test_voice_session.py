import base64
import io
import json
import wave
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest

from wechat_agent.config import AgentConfig
from wechat_agent.core.session import SessionRuntime
from wechat_agent.core.tools import ToolRegistry
from wechat_agent.core.voice import voice_allowed
from wechat_agent.providers.dashscope_voice import DashScopeVoice, VoiceError
from wechat_agent.storage.db import Database
from wechat_agent.tools.all import register_all_tools
from wechat_agent.types import InboundEvent, LLMResponse, ToolCall


def wav(seconds=1):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as f:
        f.setparams((1, 2, 16000, 0, "NONE", ""))
        f.writeframes(bytes(32000 * seconds))
    return buf.getvalue()


@pytest.fixture
def rt(tmp_path, monkeypatch):
    cfg = AgentConfig(data_dir=tmp_path, personas_dir=Path(__file__).resolve().parents[1] / "personas",
                      agent_token="fake-voice-token", dashscope_api_key="dummy", admin_user_id="admin",
                      group_cooldown_s=0, burst_quiet_s=0)
    db = Database(cfg.db_path)
    reg = ToolRegistry()
    register_all_tools(reg, config=cfg)
    provider = Mock()
    provider.chat.return_value = LLMResponse(content="你好")
    runtime = SessionRuntime(config=cfg, db=db, provider=provider, registry=reg)
    monkeypatch.setattr(DashScopeVoice, "transcribe", Mock(return_value="在干嘛"))
    monkeypatch.setattr(DashScopeVoice, "synthesize", Mock(return_value=wav()))
    yield runtime
    db.close()


def message(**kwargs):
    return replace(InboundEvent("a", "admin", False, "admin", "测试", "[语音]",
                                raw_msg_type="语音", voice_b64=base64.b64encode(wav()).decode()), **kwargs)


def voice_call():
    return LLMResponse(tool_calls=(ToolCall("c1", "send_voice", {"text": "在聊天呢"}),))


@pytest.mark.parametrize("first", [True, False])
@pytest.mark.parametrize("failed", [True, False])
def test_mixed_reply_order_and_fallback(rt, first, failed):
    rt.provider.chat.return_value = LLMResponse(tool_calls=(ToolCall("m", "send_voice", {
        "text": "在聊天呢", "companion": "这是地址", "text_first": first}),))
    if failed:
        DashScopeVoice.synthesize.side_effect = VoiceError("offline")
    result = rt.handle_event(message())
    assert len(result.outbound_ids) == 2
    items = [rt.poll_next_outbound(0) for _ in range(2)]
    expected = [("text", "这是地址"), ("text" if failed else "voice", "在聊天呢")]
    assert [(i["kind"], i["text"]) for i in items] == (expected if first else expected[::-1])
    assert rt.poll_next_outbound(0) is None


def test_round_trip(rt):
    rt.provider.chat.return_value = voice_call()
    event = message(server_msg_id="123")
    result = rt.handle_event(event)
    assert result.reply_text == "在聊天呢"
    assert rt.provider.chat.call_count == 1
    assert "在干嘛" in str(rt.provider.chat.call_args.kwargs["messages"])
    command = rt.poll_next_outbound(0)
    assert command["kind"] == "voice"
    path = rt.config.media_dir / json.loads(command["mediaFile"])[0]
    assert path.read_bytes() == wav()
    assert rt.handle_event(event).duplicate
    assert DashScopeVoice.transcribe.call_count == 1
    rt.ack_outbound(command["id"], ok=False, error="voice_delivery_uncertain")
    assert not path.exists()
    assert rt.poll_next_outbound(0) is None


def test_voice_companion_and_speech_use_plain_text(rt):
    rt.provider.chat.return_value = LLMResponse(tool_calls=(ToolCall("say", "send_voice", {
        "text": "**在的**", "companion": "点[这里](https://example.org/test)"}),))
    result = rt.handle_event(message())
    assert len(result.outbound_ids) == 2
    assert [rt.poll_next_outbound(0)["text"] for _ in range(2)] == ["在的", "点这里 https://example.org/test"]
    assert DashScopeVoice.synthesize.call_args.args[0] == "在的"


def test_mute_scope_and_expiry(rt):
    allowed = lambda uid, text, t: voice_allowed(rt.db, "group:g", uid, text, t)
    assert not allowed("a", "以后别发语音了", 100)
    assert allowed("b", "hello", 110)
    assert voice_allowed(rt.db, "group:other", "a", "hello", 110)
    assert not allowed("a", "hello", 1899)
    assert allowed("a", "hello", 1900)
    assert not allowed("a", "两小时不要发语音", 2000)
    assert not allowed("a", "hello", 6000)
    assert allowed("a", "恢复语音", 6001)


def test_explicit_group_voice_request(rt):
    group = "voice@chatroom"
    rt.set_group_enabled(group, True)
    rt.speech.config = replace(rt.config, voice_chances=(0, 0))
    rt.provider.chat.return_value = LLMResponse(content="可莉这边发不了语音，看来得让冒牌可莉代劳了🥺")
    result = rt.handle_event(InboundEvent("voice-request", group, True, "member", "测试",
                                          "@原神派蒙 给我发语音", mentioned=True))
    assert result.accepted
    assert "send_voice" in str(rt.provider.chat.call_args.kwargs["tools"])
    packet = rt.poll_next_outbound(0)
    assert packet["kind"] == "voice"
    assert "发不了" not in packet["text"]


@pytest.mark.parametrize("prompt,kind", [
    ("快发条语音，让大家鉴定一下谁才是真可莉！", "voice"),
    ("给我发语音", "voice"),
    ("为什么没发语音", "text"),
    ("别给我发语音", "text"),
    ("这条只用文字，别发语音", "text"),
    ("看看这个[引用 给我发语音]", "text"),
])
def test_voice_choice_respects_intent(rt, prompt, kind):
    rt.provider.chat.return_value = LLMResponse(content="听得见吗？")
    rt.handle_event(message(raw_msg_type="文本", text=prompt, voice_b64=""))
    assert rt.poll_next_outbound(0)["kind"] == kind


def test_voice_choice_respects_mute(rt):
    voice_allowed(rt.db, "dm:admin", "admin", "半小时不要发语音", rt.db.now())
    rt.handle_event(message(raw_msg_type="文本", text="给我发语音", voice_b64=""))
    assert rt.poll_next_outbound(0)["kind"] == "text"
    DashScopeVoice.synthesize.assert_not_called()


def test_managed_voice_fallback_only_before_submit(rt):
    rt.provider.chat.return_value = voice_call()
    rt.handle_event(message())
    cmd = rt.poll_next_outbound(0)
    for _ in range(2):
        rt.ack_outbound(cmd["id"], ok=False, error="managed_voice_before_submit")
    backup = rt.poll_next_outbound(0)
    assert backup["kind"] == "text" and backup["text"] == cmd["text"]
    rt.ack_outbound(backup["id"], ok=False, error="managed_text_unverified")
    assert rt.poll_next_outbound(0) is None


def test_fallback_keeps_mixed_turn_order(rt):
    rt.provider.chat.return_value = LLMResponse(tool_calls=(ToolCall("m", "send_voice", {
        "text": "先说这句", "companion": "然后给你地址"}),))
    rt.handle_event(message())
    voice = rt.poll_next_outbound(0)
    assert voice["kind"] == "voice"
    rt.ack_outbound(voice["id"], ok=False, error="managed_voice_before_submit")
    backup = rt.poll_next_outbound(0)
    assert backup["kind"] == "text" and backup["text"] == "先说这句"
    assert rt.poll_next_outbound(0)["text"] == "然后给你地址"
    assert rt.poll_next_outbound(0) is None


@pytest.mark.parametrize("prompt,kind", [("给我发语音", "text"), ("给我发一条长语音", "voice")])
def test_long_audio_requires_explicit_request(rt, prompt, kind):
    rt.provider.chat.return_value = voice_call()
    DashScopeVoice.synthesize.return_value = wav(16)
    rt.handle_event(message(text=prompt, raw_msg_type="文本", voice_b64=""))
    assert rt.poll_next_outbound(0)["kind"] == kind


def test_managed_mentions_use_normal_burst_and_group_bubbles(rt):
    rt.config = replace(rt.config, managed_console=True, burst_quiet_s=.5)
    group = "voice@chatroom"
    rt.set_group_enabled(group, True)
    parts = ["今天下午的会议改到三点了。", "记得提前十分钟到会议室准备材料！", "另外把上周的进度报告也带上。"]
    text = "".join(parts)
    rt.provider.chat.return_value = LLMResponse(content=text)
    rt.coalescer.coalesce_burst = Mock(wraps=rt.coalescer.coalesce_burst)
    rt.handle_event(InboundEvent("mixed", group, True, "member", "测试", "@助手 今天怎么样", mentioned=True))
    rt.coalescer.coalesce_burst.assert_called_once()
    assert [rt.poll_next_outbound(0)["text"] for _ in parts] == parts
    assert rt.poll_next_outbound(0) is None


def test_notification_during_empty_lease_does_not_sleep(rt, monkeypatch):
    first = True

    def race():
        nonlocal first
        if first:
            first = False
            rt._notify_outbound()
            return None
        return {"id": 2}

    monkeypatch.setattr(rt, "_lease_one_outbound", race)
    wait = Mock()
    monkeypatch.setattr(rt._outbound_cond, "wait", wait)
    assert rt.poll_next_outbound(1) == {"id": 2}
    wait.assert_not_called()


def test_managed_sender_checks_stop_and_deadline():
    import threading
    import time
    from adapters.windows_wechat.managed import select_target
    stop = threading.Event()
    ui = Mock()
    ui.current_chat.return_value = "群"
    assert not select_target(ui, "群", True, stop, time.time()-31)
    ui.ensure_window.assert_not_called()
    assert select_target(ui, "群", True, stop, time.time()+30)
    ui.current_chat.return_value = "另一个群"
    assert not select_target(ui, "群", True, stop, time.time()+30)
    ui.ensure_window.side_effect = lambda: stop.set() or True
    assert not select_target(ui, "群", True, stop, time.time()+30)
    assert ui.cancelled()


@pytest.mark.parametrize("stages,result,reconnects", [
    ([TimeoutError(), "sending", "verify"], "verify", 1),
    (["sending", TimeoutError()], "verify", 1),
    (["recording", TimeoutError()], "managed_recording_unresolved", 0),
    (["recording", "uncertain"], "uncertain", 0),
    (["recording", "unsafe"], "managed_recording_unresolved", 0),
])
def test_desktop_recovery_boundary(monkeypatch, stages, result, reconnects):
    import threading
    import time
    from adapters.windows_wechat import managed
    monkeypatch.setattr(managed, "idle_seconds", lambda: 5)
    sender = managed.DesktopSender(threading.Event(), Mock())
    sender.connect = Mock(return_value=True)
    sender.cancelled = threading.Event()
    sender.pipe = Mock()
    sender.wait = Mock(side_effect=stages)
    clips = [wav()] if stages[0] == "recording" else []
    assert sender.send("群", True, "测试", clips, time.time()+30) == result
    assert sender.connect.call_count == reconnects
    if result == "managed_recording_unresolved":
        assert sender.send("群", True, "测试", [], time.time()+30) == "managed_paused"


def test_guard_and_fallback(rt):
    rt.provider.chat.side_effect = [
        LLMResponse(tool_calls=(ToolCall("c1", "delete_reminder", {"id": 1}),)),
        voice_call(),
    ]
    DashScopeVoice.synthesize.side_effect = VoiceError("offline")
    result = rt.handle_event(message())
    assert not result.tool_traces[0].executed
    assert result.reply_text == "在聊天呢"
    assert rt.poll_next_outbound(0)["kind"] == "text"


def test_group_reference(rt):
    group = "123@chatroom"
    rt.sync_heartbeat(startup=True, self_nick="机器人",
                      groups=[{"id": group, "name": "测试群", "memberCount": 3}])
    rt.handle_event(message(event_id="setup", text="/开群 测试群", raw_msg_type="文本", voice_b64=""))
    rt.poll_next_outbound(0)
    ev = message(is_group=True, conversation_id=group, sender_id="member", server_msg_id="22")
    assert rt.handle_event(ev).ambient_only
    assert not DashScopeVoice.transcribe.called
    result = rt.handle_event(replace(ev, event_id="b", server_msg_id="23",
                                     raw_msg_type="引用", voice_reference="22", text="/转文字"))
    assert result.reply_text == "在干嘛"
    assert not rt.provider.chat.called


def test_disabled_on_mute(rt):
    rt.handle_event(message(raw_msg_type="文本", text="先别发语音", voice_b64=""))
    assert "send_voice" not in str(rt.provider.chat.call_args.kwargs["tools"])


def test_transcription_unavailable(rt):
    result = rt.handle_event(message(voice_b64=""))
    assert "没听清" in result.reply_text
    assert not rt.provider.chat.called



def test_expired_voice_never_replayed(rt):
    rt.provider.chat.return_value = voice_call()
    rt.handle_event(message())
    command = rt.poll_next_outbound(0)
    with rt.db.transaction() as conn:
        conn.execute("UPDATE outbound_commands SET lease_until = 1")
    assert rt.poll_next_outbound(0) is None
    assert not (rt.config.media_dir / json.loads(command["mediaFile"])[0]).exists()


def test_long_voice_and_persona(rt, tmp_path):
    from wechat_agent.types import OutboundItem
    rt.speech.config = replace(rt.config, personas_dir=tmp_path)
    (tmp_path / "other.md").write_text(
        "---\nvoice_id: custom\nvoice_rate: 1.1\nvoice_style: 温柔\n---\n", encoding="utf8")
    DashScopeVoice.synthesize.side_effect = [wav(31), wav(15)]
    with pytest.raises(VoiceError, match="too long"):
        rt.speech.synthesize(OutboundItem("voice", "第一句。第二句。"), "other")
    item = rt.speech.synthesize(OutboundItem("voice", "第二句。"), "other")
    assert len(json.loads(item.media_file)) == 1
    DashScopeVoice.synthesize.assert_any_call("第二句。", "custom", "温柔", rate=1.1)
    rt.speech.cleanup(item.media_file)
    assert not list(rt.config.media_dir.glob("*.wav"))


def test_voice_mood_scope_and_persona(rt, monkeypatch, tmp_path):
    import shutil
    from wechat_agent.types import OutboundItem
    from wechat_agent.core.voice_profile import infer_emotion
    # Exercise built-in emotion support independently of local clone bindings.
    for name in ("klee.md", "assistant.md"):
        shutil.copy(rt.config.personas_dir / name, tmp_path)
    rt.speech.config = replace(rt.config, personas_dir=tmp_path)
    assert infer_emotion("轻柔安慰", "别难过") == "neutral"
    assert infer_emotion("", "好耶！") == "happy"
    clock = Mock(return_value=100)
    monkeypatch.setattr("wechat_agent.core.voice.time.time", clock)

    def reply(persona, scope, hint=""):
        item = rt.speech.synthesize(OutboundItem("voice", "我在呢", media_file=hint), persona, scope)
        rt.speech.cleanup(item.media_file)
        return DashScopeVoice.synthesize.call_args.args[1:]

    assert reply("klee", "g1", "委屈") == ("longhuhu_v3", "你说话的角色是可爱孩童，你说话的情感是sad。")
    assert reply("assistant", "g1") == ("longanhuan", "你说话的情感是neutral。")
    assert "neutral" in reply("klee", "g2")[1]
    assert "sad" in reply("klee", "g1")[1]
    clock.return_value = 401
    assert "neutral" in reply("klee", "g1")[1]


def test_bound_voice_fallback(rt, tmp_path):
    from wechat_agent.core.voice_profile import bind_voice, binding_path, load_profile
    cfg = replace(rt.config, personas_dir=tmp_path)
    (tmp_path / "custom.md").write_text("---\nvoice_id: longhuhu_v3\n---\n", "utf8")
    bind_voice(cfg, "custom", "clone-id")
    profile = load_profile(cfg, "custom")
    service = Mock()
    service.synthesize.side_effect = [VoiceError("HTTP 404 VoiceNotFound"), wav()]
    assert profile.render(service, "你好", "happy") == wav()
    assert [c.args[1] for c in service.synthesize.call_args_list] == ["clone-id", "longhuhu_v3"]
    binding_path(cfg, "custom").unlink()
    assert load_profile(cfg, "custom").voice == "longhuhu_v3"
    with pytest.raises(ValueError):
        bind_voice(cfg, "../invalid", "x")


def test_concurrent_transcription(rt):
    from concurrent.futures import ThreadPoolExecutor
    from wechat_agent.types import Scope
    scope = Scope("dm", "dm:admin", "admin")
    ev = message()
    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(lambda _: rt.speech.transcribe(ev, scope), range(2)))
    assert results[0] == results[1]
    DashScopeVoice.transcribe.assert_called_once()


def test_group_admin_only(rt):
    group = "456@chatroom"
    rt.set_group_enabled(group, True, "群")
    ev = message(is_group=True, conversation_id=group, sender_id="member",
                 raw_msg_type="文本", text="/语音 全量转写 开", voice_b64="")
    rt.handle_event(ev)
    assert not rt.speech.enabled("group:" + group, "all")
    rt.handle_event(replace(ev, sender_id="admin", event_id="other"))
    assert rt.speech.enabled("group:" + group, "all")


def test_windows_quoted_audio_extraction(tmp_path, monkeypatch):
    from adapters.windows_wechat.voice import attach_voice
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    db = Mock()
    db.get_voice_rows.return_value = [{"server_id": 82, "local_id": 7, "shard": "a"}]
    loader = Mock()
    sample = tmp_path / "audio.wav"
    sample.write_bytes(wav())
    loader.download_voice.return_value = str(sample)
    policy = Mock(return_value={"input": True, "all": False})
    payload = {"conversationId": "g@chatroom", "isGroup": True, "rawMsgType": "语音"}
    attach_voice(payload, {}, db, loader, policy)
    loader.download_voice.assert_not_called()
    payload.update(rawMsgType="引用", rawPayload=(
        "<msg><appmsg><type>57</type><title>/转文字</title>"
        "<refermsg><type>34</type><svrid>82</svrid></refermsg></appmsg></msg>"))
    attach_voice(payload, {}, db, loader, policy)
    assert payload["voiceReference"] == "82"
    assert base64.b64decode(payload["voiceBase64"]) == wav()
    assert loader.download_voice.call_args.args == ("g@chatroom", 7)


def test_http_voice_roundtrip(rt):
    import threading
    import httpx
    from wechat_agent.gateway.http_server import make_http_server
    rt.provider.chat.return_value = voice_call()
    server = make_http_server(rt, host="127.0.0.1", port=0, test_peer="admin")
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with httpx.Client(base_url=f"http://127.0.0.1:{server.server_port}/wechat/agent/",
                          headers={"Authorization": "Bearer " + rt.config.agent_token},
                          trust_env=False, timeout=10) as client:
            for invalid in ({"conversationId": "someone"}, {"conversationId": "admin", "isGroup": True},
                            {"conversationId": "admin", "senderId": "someone"}):
                assert client.post("events", json=invalid).status_code == 403
            assert client.post("heartbeat", json={}).status_code == 403
            assert client.post("voice-policy", json={"conversationId": "admin"}).json()["input"]
            assert client.post("events", json={
                "conversationId": "admin", "eventId": "voice:1", "rawMsgType": "语音",
                "voiceBase64": message().voice_b64,
            }).is_success
            cmd = client.get("next?wait=5").json()["command"]
            assert cmd["kind"] == "voice"
            assert client.get("media/" + json.loads(cmd["mediaFile"])[0]).content == wav()
            assert client.post("result", json={"commandId": cmd["id"], "ok": True}).is_success
            assert not list(rt.config.media_dir.glob("*.wav"))
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
