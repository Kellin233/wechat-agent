"""Generate an offline listening page using short, synthetic demo lines only."""
import argparse
import html
import sys
import uuid
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from wechat_agent.config import AgentConfig
from wechat_agent.billing import Billing
from wechat_agent.storage.db import Database
from wechat_agent.core.voice import wav_seconds
from wechat_agent.core.voice_profile import binding_path, load_profile
from wechat_agent.providers.dashscope_voice import DashScopeVoice

LINES = {
    "neutral": ("日常", "今天的云朵，好像一只小兔子。"),
    "happy": ("开心", "好耶！我们一起去看彩虹吧！"),
    "sad": ("委屈", "唔……我还以为，你把我忘了呢。"),
    "surprised": ("惊讶", "诶？这颗星星，真的会唱歌吗？"),
}
PAGE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>人设试听</title><style>
body{max-width:880px;margin:48px auto;padding:0 20px;background:#f7f5f0;color:#263936;font:16px/1.6 system-ui}
main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,335px),1fr));gap:16px}
article{background:white;border:1px solid #e6e2da;padding:20px;border-radius:16px}
small{color:#536863}strong{color:#ad4526}audio{width:100%;margin-top:14px}
</style><h1>人设试听</h1><p>同一句话，听听两个角色的区别。播放使用本地录音，无需联网。</p><main>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--persona", nargs="+", default=["klee", "keqing"])
    parser.add_argument("--emotion", nargs="+", choices=LINES, default=list(LINES))
    args = parser.parse_args()
    cfg = AgentConfig.from_env(ROOT / ".env")
    cfg = replace(cfg, personas_dir=ROOT / cfg.personas_dir)
    out = ROOT / "data" / "voice_preview"
    out.mkdir(parents=True, exist_ok=True)
    cards = []
    with closing(Database(ROOT / cfg.db_path)) as db, httpx.Client(timeout=35, trust_env=False) as client:
        service = DashScopeVoice(client, cfg.dashscope_api_key)
        service.billing = Billing(db, cfg)
        for emotion in args.emotion:
            label, text = LINES[emotion]
            for persona in args.persona:
                binding_path(cfg, persona)
                if not any((cfg.personas_dir / (persona + ext)).is_file() for ext in (".md", ".txt")):
                    parser.error("找不到人设 " + persona)
                profile = load_profile(cfg, persona)
                with service.billing.scope("preview", persona, "preview-" + uuid.uuid4().hex):
                    clip = profile.render(service, text, emotion)
                duration = wav_seconds(clip)
                name = uuid.uuid4().hex + ".wav"
                (out / name).write_bytes(clip)
                status = "已去除指令" if service.style_dropped else (
                    "使用备用音色" if service.used_voice != profile.voice else
                    "已接受指令" if profile.instruction(emotion) else "默认语气")
                title = {"klee": "可莉", "keqing": "刻晴", "assistant": "助手"}.get(persona, persona)
                print(persona, emotion, status, round(duration, 2), name, flush=True)
                cards.append(f"<article><strong>{html.escape(title)} · {label}</strong><p>{text}</p>"
                             f"<small>{html.escape(service.used_voice)} · {duration:.1f} 秒 · {status}</small>"
                             f'<audio controls preload="none" src="{name}"></audio></article>')
    page = out / "index.html"
    page.write_text(PAGE + "".join(cards) + "</main></html>", "utf8")
    print(page)


if __name__ == "__main__":
    main()
