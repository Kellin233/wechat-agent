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
from wechat_agent.core.voice_profile import EMOTIONS, infer_emotion, load_profile
from wechat_agent.providers.dashscope_voice import DashScopeVoice, VoiceError
from wechat_agent.providers.tls import client_verify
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


def explicit_voice(text):
    """Only a direct request, never a quotation, opt-out or discussion of voice."""
    text = text.split("[引用", 1)[0].strip()
    if re.search(r"别|不要|不用|不想|不方便|不许|禁止|停止|只.{0,3}文字|转文字|怎么|为什么|发不了|没法|不能|他说|她说", text):
        return False
    return bool(re.search(
        r"(?:^|[\s，。！!？?、：:])(?:请|麻烦|能不能|可以|能|你|快|再|也|就|给我|给大家|帮我)*"
        r"(?:发(?:送)?(?:给我|给大家)?(?:一?[条个段句]|个)?语音|用语音(?:回复|回答|回|说|念|读|讲|打|告诉)|"
        r"语音(?:回复|回答|说|回我)|朗读给我听)", text))


def spoken_reply(text, persona):
    if re.search(r"(?:发不了|不能发|没法发|无法发|不支持|不会发|没法用|无法使用|不能用).{0,8}语音", text):
        return "可莉来啦，听得见我的声音吗？" if persona == "klee" else "我在呢，听得见我的声音吗？"
    return text


def request_voice(ctx, args):
    text = str(args.get("text") or "").strip()
    if not text or len(text) > 600 or re.search(r"https?://|\x60", text):
        return ToolResult(False, error="请改用文字回复。")
    style = str(args.get("emotion") or args.get("instruction") or "").strip()[:50]
    items = [OutboundItem("voice", text, media_file=style)]
    companion = args.get("companion")
    if isinstance(companion, str) and companion.strip() and companion.strip() != text:
        items.insert(0 if args.get("text_first") is True else 1, OutboundItem(text=companion.strip()))
    return ToolResult(True, outbound_media=tuple(items),
                      llm_summary="本轮已选择语音回复。")


def register_voice_tools(registry):
    registry.register(ToolSpec(
        name="voice_policy", commands=("/语音",), handler=voice_policy,
        required_capability="group_mod", help_usage="/语音 接收|回复|全量转写 开|关",
        help_desc="管理当前会话的语音功能"))
    registry.register(ToolSpec(
        name="send_voice", handler=request_voice, expose_to_llm=True, skill_scoped=True,
        description="发送一条语音，可附一条互补文字。每轮单独调用一次，按上下文决定顺序。",
        parameters_schema={"type": "object", "properties": {
            "text": {"type": "string", "description": "直接朗读的口语内容，不含表情、网址或格式标记"},
            "companion": {"type": "string", "description": "可选的补充文字，不重复语音内容"},
            "text_first": {"type": "boolean", "description": "先发送补充文字时设为 true"},
            "emotion": {"type": "string", "enum": list(EMOTIONS), "description": "本句说话情绪，按人设和上下文选择。安慰、认真用 neutral"},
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


class Speech:
    def __init__(self, config, db, billing=None):
        self.billing = billing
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

    def offer(self, scope, text, voice_input):
        chances = self.config.voice_chances
        if chances is None or voice_input or re.search(r"语音|念给|读给|说给|朗读|听听.*声音", text):
            return True
        last = state(self.db, f"voice:last:{scope.scope_id}", 0)
        chance = chances[int(scope.scope_type == "group")]
        return time.time() - last >= 300 and uuid.uuid4().int % 100 < chance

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
                    with httpx.Client(timeout=35, trust_env=False, verify=client_verify(trust_env=False)) as client:
                        service = DashScopeVoice(client, self.config.dashscope_api_key)
                        service.billing = self.billing
                        text = service.transcribe(data)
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

    def synthesize(self, item, persona, scope_id="", *, limit=30):
        profile = load_profile(self.config, persona)
        mood = infer_emotion(item.media_file, item.text)
        key = f"voice:mood:{scope_id}:{persona}"
        previous = state(self.db, key, {}) if scope_id and not mood else {}
        inherited = previous.get("emotion") if previous.get("until", 0) > time.time() else ""
        with httpx.Client(timeout=35, trust_env=False, verify=client_verify(trust_env=False)) as client:
            service = DashScopeVoice(client, self.config.dashscope_api_key)
            service.billing = self.billing
            wav = profile.render(service, item.text, mood or inherited)
        if wav_seconds(wav) > min(30, limit, self.config.voice_max_duration):
            raise VoiceError("Reply too long")
        if scope_id and mood:
            save(self.db, key, {"emotion": mood, "until": time.time() + 300})
        if scope_id and self.config.voice_chances is not None:
            save(self.db, f"voice:last:{scope_id}", time.time())
        root = self.config.media_dir
        root.mkdir(parents=True, exist_ok=True)
        name = f"voice_{uuid.uuid4().hex}.wav"
        try:
            (root / name).write_bytes(wav)
        except OSError:
            (root / name).unlink(missing_ok=True)
            raise
        return OutboundItem("voice", item.text, "/wechat/agent/media/" + name, json.dumps([name]))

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
