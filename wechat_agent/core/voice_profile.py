"""Persona settings shared by real replies and offline playback previews."""
import re
import uuid
from dataclasses import dataclass

from wechat_agent.memory.context import parse_persona_frontmatter
from wechat_agent.providers.dashscope_voice import VoiceError

EMOTIONS = ("neutral", "happy", "sad", "surprised", "angry", "fearful", "disgusted")
SYSTEM_VOICES = {"longhuhu_v3", "longanhuan", "longanyang"}


def infer_emotion(hint, text=""):
    if hint in EMOTIONS:
        return hint
    for source in (hint, text):
        for label, pattern in (
            ("neutral", "安慰|轻柔|平静|认真|温柔|别难过|别害怕|不要怕"),
            ("sad", "委屈|难过|呜呜|失落|伤心"),
            ("surprised", "惊讶|震惊|真的吗[？！?!]|[？?][！!]"),
            ("fearful", "害怕|吓死|恐惧"), ("angry", "生气|愤怒|气死"),
            ("disgusted", "厌恶|恶心"), ("happy", "开心|兴奋|好耶|哈哈|太棒|高兴"),
        ):
            if re.search(pattern, source):
                return label
    return ""


def binding_path(config, persona):
    if not re.fullmatch(r"[\w-]+", persona):
        raise ValueError("无效的人设名称")
    return config.personas_dir / ".voices" / (persona + ".txt")


def bind_voice(config, persona, voice):
    path = binding_path(config, persona)
    if not re.fullmatch(r"[\w-]+", voice):
        raise ValueError("无效的音色 ID")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix("." + uuid.uuid4().hex)
    try:
        tmp.write_text(voice, encoding="utf8")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


@dataclass(frozen=True)
class Profile:
    voice: str
    fallback: str
    rate: float
    role: str
    style: str
    locked: bool = False

    def instruction(self, emotion):
        if self.voice not in SYSTEM_VOICES:
            return self.style
        if emotion not in EMOTIONS:
            emotion = infer_emotion(self.style) or "neutral"
        prefix = ""
        if self.voice == "longhuhu_v3" and self.role in ("元气少女", "可爱孩童", "傲娇公主", "机器人"):
            prefix = f"你说话的角色是{self.role}，"
        return f"{prefix}你说话的情感是{emotion}。"

    def render(self, service, text, emotion):
        try:
            return service.synthesize(text, self.voice, self.instruction(emotion), rate=self.rate)
        except VoiceError as exc:
            if self.locked or not self.fallback or self.voice == self.fallback or not str(exc).startswith(("HTTP 400 ", "HTTP 404 ")):
                raise
            backup = Profile(self.fallback, "", self.rate, self.role, "")
            return backup.render(service, text, emotion)


def load_profile(config, persona):
    fields = {}
    for ext in (".md", ".txt"):
        path = config.personas_dir / f"{persona}{ext}"
        if path.is_file() and path.resolve().parent == config.personas_dir.resolve():
            fields, _ = parse_persona_frontmatter(path.read_text("utf-8"))
            break
    fields.update(config.voice_profiles.get(persona, {}))
    try:
        rate = float(fields.get("voice_rate") or 1)
    except (ValueError, TypeError):
        rate = 1.0
    default = fields.get("voice_id") or config.voice_id
    voice = default
    if re.fullmatch(r"[\w-]+", persona):
        binding = binding_path(config, persona)
        if binding.is_file():
            voice = binding.read_text("utf8").strip() or default
    style = "，".join(filter(None, (fields.get("voice_style"), fields.get("voice_pitch"))))
    return Profile(voice, default if voice != default else fields.get("voice_fallback", ""),
                   rate if 0.5 <= rate <= 2 else 1.0, fields.get("voice_role", ""), style,
                   locked=persona in ("klee", "keqing") and voice != default)
