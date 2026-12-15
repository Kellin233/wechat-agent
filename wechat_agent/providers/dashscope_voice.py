"""Beijing DashScope speech client. Keep credentials on the agent server."""
import base64
import io
import re
import wave
from urllib.parse import urlsplit

import httpx


class VoiceError(RuntimeError):
    pass


def normalize_wav(data: bytes) -> bytes:
    """Rewrite streaming WAV length placeholders using the actual PCM payload."""
    try:
        with wave.open(io.BytesIO(data)) as src:
            params = src.getparams()
            pcm = src.readframes(src.getnframes())
    except (wave.Error, EOFError):
        raise VoiceError("Invalid WAV") from None
    if not pcm or len(pcm) % (params.nchannels * params.sampwidth):
        raise VoiceError("Incomplete PCM frames")
    out = io.BytesIO()
    with wave.open(out, "wb") as dst:
        dst.setparams(params._replace(nframes=0))
        dst.writeframes(pcm)
    return out.getvalue()


class DashScopeVoice:
    def __init__(self, client: httpx.Client, api_key: str, workspace: str = ""):
        if not api_key.strip():
            raise VoiceError("Missing DASHSCOPE_API_KEY")
        if workspace and not re.fullmatch(r"[a-zA-Z0-9-]+", workspace):
            raise VoiceError("Invalid workspace ID")
        self.client = client
        self._key = api_key.strip()
        self.base = (f"https://{workspace}.cn-beijing.maas.aliyuncs.com"
                     if workspace else "https://dashscope.aliyuncs.com")

    def _post(self, path, body):
        try:
            response = self.client.post(self.base + path, json=body, follow_redirects=False,
                                        headers={"Authorization": f"Bearer {self._key}"})
        except httpx.RequestError as exc:
            raise VoiceError(type(exc).__name__) from None
        if not response.is_success:
            try:
                code = response.json().get("code", "")
            except (ValueError, AttributeError):
                code = ""
            if not re.fullmatch(r"[A-Za-z0-9_.]{1,80}", str(code)):
                code = "RequestFailed"
            raise VoiceError(f"HTTP {response.status_code} {code}")
        return response.json()

    def synthesize(self, text: str, voice: str = "longanyang", instruction: str = "", *, rate: float = 1.0) -> bytes:
        params = {"text": text, "voice": voice, "format": "wav", "sample_rate": 24000, "rate": rate}
        if instruction:
            params["instruction"] = instruction
        path = "/api/v1/services/audio/tts/SpeechSynthesizer"
        body = {"model": "cosyvoice-v3-flash", "input": params}
        try:
            data = self._post(path, body)
        except VoiceError as exc:
            # Some system voices accept only a fixed set of style instructions.
            if not instruction or str(exc) != "HTTP 400 InvalidParameter":
                raise
            params.pop("instruction")
            data = self._post(path, body)
        url = data["output"]["audio"]["url"]
        dest = urlsplit(url)
        if (dest.scheme not in ("http", "https")
                or dest.netloc != "dashscope-result-bj.oss-cn-beijing.aliyuncs.com"):
            raise VoiceError("Unexpected audio location")
        # The Beijing endpoint can return a signed HTTP link. Use TLS for the download.
        url = dest._replace(scheme="https").geturl()
        try:
            response = self.client.send(httpx.Request("GET", url), auth=None, follow_redirects=False)
        except httpx.RequestError as exc:
            raise VoiceError(type(exc).__name__) from None
        if not response.is_success or response.content[8:12] != b"WAVE":
            raise VoiceError(f"Invalid audio (HTTP {response.status_code})")
        return normalize_wav(response.content)

    def enroll(self, wav: bytes) -> str:
        encoded = base64.b64encode(normalize_wav(wav)).decode("ascii")
        data = self._post("/api/v1/services/audio/tts/customization", {
            "model": "voice-enrollment", "input": {
                "action": "create_voice", "target_model": "cosyvoice-v3-flash",
                "prefix": "wechat", "audio": "data:audio/wav;base64," + encoded,
            },
        })
        return data["output"]["voice_id"]

    def voice_status(self, voice_id: str) -> str:
        data = self._post("/api/v1/services/audio/tts/customization", {
            "model": "voice-enrollment", "input": {"action": "query_voice", "voice_id": voice_id},
        })
        return data["output"]["status"]

    def transcribe(self, wav: bytes) -> str:
        encoded = base64.b64encode(wav).decode("ascii")
        data = self._post("/compatible-mode/v1/chat/completions", {
            "model": "qwen3-asr-flash",
            "messages": [{"role": "user", "content": [
                {"type": "input_audio", "input_audio": {"data": "data:audio/wav;base64," + encoded}}
            ]}],
        })
        content = data["choices"][0]["message"]["content"]
        if not isinstance(content, str):
            raise VoiceError("Missing transcript")
        return content.strip()
