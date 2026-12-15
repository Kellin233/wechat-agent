import base64
import io
import json
import wave
from dataclasses import replace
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
    cfg = AgentConfig(data_dir=tmp_path, agent_token="fake-voice-token", dashscope_api_key="dummy", admin_user_id="admin",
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
    DashScopeVoice.synthesize.side_effect = [wav(31), wav(15), wav(16)]
    item = rt.speech.synthesize(OutboundItem("voice", "第一句。第二句。"), "other")
    assert len(json.loads(item.media_file)) == 2
    DashScopeVoice.synthesize.assert_any_call("第二句。", "custom", "温柔", rate=1.1)
    rt.speech.cleanup(item.media_file)
    assert not list(rt.config.media_dir.glob("*.wav"))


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

