import base64
import io
import json
import wave

import httpx
import pytest

from wechat_agent.providers.dashscope_voice import DashScopeVoice, VoiceError


@pytest.mark.parametrize("style", ["", "温柔地说"])
def test_voice_round_trip(style):
    requests = []
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as writer:
        writer.setparams((1, 2, 24000, 0, "NONE", ""))
        writer.writeframes(bytes(4800))
    data = bytearray(buffer.getvalue())
    data[40:44] = b"\xff" * 4
    host = "dashscope-result-bj.oss-cn-beijing.aliyuncs.com"

    def handle(request):
        if request.method == "GET":
            assert request.url.scheme == "https" and request.url.host == host
            assert "authorization" not in request.headers
            return httpx.Response(200, content=bytes(data))
        assert request.headers["authorization"] == "Bearer dummy"
        body = json.loads(request.content)
        if body["model"] == "cosyvoice-v3-flash":
            requests.append(body["input"].get("instruction"))
            if body["input"].get("instruction"):
                return httpx.Response(400, json={"code": "InvalidParameter"})
            return httpx.Response(200, json={"output": {"audio": {"url": f"http://{host}/sample"}}})
        assert body["model"] == "qwen3-asr-flash"
        uri = body["messages"][0]["content"][0]["input_audio"]["data"]
        assert base64.b64decode(uri.split(",")[1]) == buffer.getvalue()
        return httpx.Response(200, json={"choices": [{"message": {"content": "你好"}}]})

    with httpx.Client(transport=httpx.MockTransport(handle)) as client:
        voice = DashScopeVoice(client, "dummy")
        assert voice.transcribe(voice.synthesize("你好", instruction=style)) == "你好"
        assert voice.style_dropped == bool(style)
        assert requests == ([style, None] if style else [None])


def test_untrusted_audio_url():
    def handle(request):
        assert request.method == "POST"
        return httpx.Response(200, json={"output": {"audio": {"url": "https://example.org/"}}})

    with httpx.Client(transport=httpx.MockTransport(handle)) as client:
        with pytest.raises(VoiceError, match="location"):
            DashScopeVoice(client, "dummy").synthesize("你好")


def test_enroll_authorized_sample():
    def handle(request):
        body = json.loads(request.content)
        assert body["model"] == "voice-enrollment"
        params = body["input"]
        if params["action"] == "delete_voice":
            assert params["voice_id"] == "test-id"
            return httpx.Response(200, json={"output": {}})
        if params["action"] == "create_voice":
            assert params["target_model"] == "cosyvoice-v3-flash"
            assert params["audio"].startswith("data:audio/wav;base64,")
            return httpx.Response(200, json={"output": {"voice_id": "test-id"}})
        assert params == {"action": "query_voice", "voice_id": "test-id"}
        return httpx.Response(200, json={"output": {"status": "OK"}})

    buf = io.BytesIO()
    with wave.open(buf, "wb") as f:
        f.setparams((1, 2, 16000, 0, "NONE", ""))
        f.writeframes(bytes(32000))
    with httpx.Client(transport=httpx.MockTransport(handle)) as client:
        service = DashScopeVoice(client, "dummy")
        assert service.voice_status(service.enroll(buf.getvalue())) == "OK"
        service.delete_voice("test-id")
