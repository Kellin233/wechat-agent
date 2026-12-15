"""Speech policy, ephemeral audio and deterministic WeChat commands."""
import base64
import io
import json
import re
import time
import uuid
import wave
from dataclasses import replace
from threading import Lock

import httpx

from wechat_agent.core.tools import ToolSpec
from wechat_agent.memory.context import parse_persona_frontmatter
from wechat_agent.providers.dashscope_voice import DashScopeVoice, VoiceError
from wechat_agent.types import OutboundItem, ToolResult


def state(db, key, default=None):
    with db.read() as conn:
        row = conn.execute("SELECT value FROM kv_state WHERE key=?", (key,)).fetchone()
    return json.loads(row[0]) if row else default


def save(db, key, value):
    with db.transaction() as conn:
        conn.execute("INSERT OR REPLACE INTO kv_state(key,value,updated_at) VALUES(?,?,?)",
                     (key, json.dumps(value), time.time()))


def voice_policy(ctx, args):
    if not ctx.actor.has_capability("group_mod"):
        return ToolResult(False, error="需要管理员权限。")
    parts = ctx.raw_args.split()
    switches = {"接收": "input", "回复": "output", "全量转写": "all"}
    if len(parts) != 2 or parts[0] not in switches or parts[1] not in ("开", "关"):
        return ToolResult(False, error="用法：/语音 接收|回复|全量转写 开|关")
    if parts[0] == "全量转写" and ctx.scope.scope_type != "group":
        return ToolResult(False, error="全量转写仅适用于群聊。")
    save(ctx.db, f"voice:{ctx.scope.scope_id}:{switches[parts[0]]}", parts[1] == "开")
    suffix = "。群内语音将提交至百炼转写。" if parts == ["全量转写", "开"] else "。"
    return ToolResult(True, display_text=f"本会话语音{parts[0]}已设为{parts[1]}{suffix}")


def request_voice(ctx, args):
    text = str(args.get("text") or "").strip()
    if not text or len(text) > 600 or re.search(r"https?://|\x60", text):
        return ToolResult(False, error="请改用文字回复。")
    style = str(args.get("instruction") or "").strip()[:50]
    return ToolResult(True, outbound_media=(OutboundItem("voice", text, media_file=style),),
                      llm_summary="本轮已选择语音回复。")


def register_voice_tools(registry):
    registry.register(ToolSpec(
        name="voice_policy", commands=("/语音",), handler=voice_policy,
        required_capability="group_mod", help_usage="/语音 接收|回复|全量转写 开|关",
        help_desc="管理当前会话的语音功能"))
    registry.register(ToolSpec(
        name="send_voice", handler=request_voice, expose_to_llm=True, skill_scoped=True,
        description="将本轮最终回答作为一条口语化语音。单独调用，不能混发其他消息。",
        parameters_schema={"type": "object", "properties": {
            "text": {"type": "string", "description": "直接朗读的口语内容，不含表情、网址或格式标记"},
            "instruction": {"type": "string", "description": "简短语气指令，如轻柔地安慰"},
        }, "required": ["text"], "additionalProperties": False}))


def voice_allowed(db, scope, user_id, text, now):
    key = f"voice:mute:{scope}:{user_id}"
    if re.search(r"(恢复语音|解除静默|可以(?:正常|继续)?发语音了)", text):
        save(db, key, 0)
    if re.search(r"(?:别|不要|禁止|停止|不想听|不方便听)(?:再|给我|用|发|听|收|回复|发送|任何|的|说)*语音|只(?:用|发|回)文字", text):
        if not re.search("这次|本次|这条", text):
            duration = re.search(r"(\d+|半|一|两|二|三|四|五|六|七|八|九|十)个?(分钟|小时|天)", text)
            seconds = 1800
            if duration:
                n, unit = duration.groups()
                count = float(n[:8]) if n.isdecimal() else (
                    0.5 if n == "半" else "〇一二三四五六七八九十".index(n.replace("两", "二")))
                seconds = count * {"分钟": 60, "小时": 3600, "天": 86400}[unit]
            save(db, key, now + seconds)
        return False
    return state(db, key, 0) <= now


def wav_seconds(data):
    with wave.open(io.BytesIO(data)) as src:
        if src.getnchannels() != 1 or src.getsampwidth() != 2:
            raise VoiceError("Expected mono PCM16")
        return src.getnframes() / src.getframerate()


def persona_voice(config, persona):
    fields = {}
    for ext in (".md", ".txt"):
        path = config.personas_dir / f"{persona}{ext}"
        if path.is_file() and path.resolve().parent == config.personas_dir.resolve():
            fields, _ = parse_persona_frontmatter(path.read_text("utf-8"))
            break
    try:
        rate = float(fields.get("voice_rate") or 1)
    except (ValueError, TypeError):
        rate = 1.0
    if not 0.5 <= rate <= 2:
        rate = 1.0
    style = "，".join(filter(None, (fields.get("voice_style"), fields.get("voice_pitch"))))
    return fields.get("voice_id") or config.voice_id, style, rate


class Speech:
    def __init__(self, config, db):
        self.config = config
        self.db = db
        self.locks = [Lock() for _ in range(32)]
        # Bridge the short interval between ASR completion and the inbox commit.
        self.recent = [None] * len(self.locks)

    def enabled(self, scope_id, feature):
        default = self.config.voice_group_all if feature == "all" else True
        if feature != "all" and not getattr(self.config, "voice_" + feature):
            return False
        return bool(self.config.dashscope_api_key and
                    state(self.db, f"voice:{scope_id}:{feature}", default))

    def transcribe(self, event, scope):
        """Return enriched event and optional direct response. Never store audio."""
        ref = event.voice_reference
        direct = not event.is_group or event.mentioned or bool(ref)
        if not self.enabled(scope.scope_id, "input"):
            return event, "当前未开启语音识别。" if direct else ""
        if not direct and not self.enabled(scope.scope_id, "all"):
            return event, ""
        if ref and event.is_group and not event.mentioned and not event.text.startswith("/转文字"):
            return event, ""
        ident = ref or event.server_msg_id or event.event_id
        key = (scope.scope_id, event.account_id, ident)
        slot = hash(key) % len(self.locks)
        with self.locks[slot]:
            recent = self.recent[slot]
            with self.db.read() as conn:
                cached = conn.execute(
                    "SELECT content FROM normalized_messages WHERE scope_id=? AND account_id=? "
                    "AND (server_msg_id=? OR event_id=?) AND msg_type='voice' LIMIT 1",
                    (*key, ident)).fetchone()
            if recent and recent[0] == key and recent[1] > time.monotonic():
                caption = recent[2]
            elif cached and cached[0].startswith("[语音消息"):
                caption = cached[0]
            else:
                try:
                    if not 0 < len(event.voice_b64) <= 6_000_000:
                        raise VoiceError("Missing audio")
                    data = base64.b64decode(event.voice_b64, validate=True)
                    seconds = wav_seconds(data)
                    if not 0 < seconds <= 65:
                        raise VoiceError("Invalid duration")
                    with httpx.Client(timeout=35, trust_env=False) as client:
                        text = DashScopeVoice(client, self.config.dashscope_api_key).transcribe(data)
                    if not text:
                        raise VoiceError("Empty transcript")
                    caption = f"[语音消息，{seconds:.1f}秒] {text}"
                    self.recent[slot] = (key, time.monotonic() + 60, caption)
                except (ValueError, VoiceError, wave.Error, EOFError, KeyError, IndexError, TypeError):
                    if ref:
                        return event, "没有取得这条语音，请重新引用一条可播放的语音。"
                    return event, "这条语音没听清，可以再发一次吗？" if direct else ""
        if ref:
            if event.text.strip().startswith("/转文字"):
                return event, caption.partition("] ")[2]
            caption = f"{event.text}\n[引用语音内容] {caption}"
        return replace(event, text=caption, voice_b64=""), None

    def synthesize(self, item, persona):
        voice, style, rate = persona_voice(self.config, persona)
        instruction = "，".join(filter(None, (style, item.media_file)))[:50]
        limit = self.config.voice_max_duration
        parts = [item.text]
        clips = []
        with httpx.Client(timeout=35, trust_env=False) as client:
            service = DashScopeVoice(client, self.config.dashscope_api_key)
            while parts:
                text = parts.pop(0)
                wav = service.synthesize(text, voice, instruction, rate=rate)
                if wav_seconds(wav) <= limit:
                    clips.append(wav)
                    continue
                if len(text) < 2 or len(parts) + len(clips) >= 3:
                    raise VoiceError("Reply too long")
                mid = len(text) // 2
                cuts = [m.end() for m in re.finditer(r"[，。？！；,\s]", text[:-1])]
                pos = min(cuts, key=lambda n: abs(n - mid), default=mid)
                parts[:0] = [text[:pos], text[pos:]]
        root = self.config.media_dir
        root.mkdir(parents=True, exist_ok=True)
        names = []
        try:
            for clip in clips:
                name = f"voice_{uuid.uuid4().hex}.wav"
                names.append(name)
                (root / name).write_bytes(clip)
        except OSError:
            for name in names:
                (root / name).unlink(missing_ok=True)
            raise
        return OutboundItem("voice", item.text, "/wechat/agent/media/" + names[0], json.dumps(names))

    def cleanup(self, manifest):
        try:
            names = json.loads(manifest)
        except (ValueError, TypeError):
            return
        if isinstance(names, list):
            for name in names:
                if isinstance(name, str) and re.fullmatch(r"voice_[a-f0-9]{32}\.wav", name):
                    try:
                        (self.config.media_dir / name).unlink(missing_ok=True)
                    except OSError:
                        pass
