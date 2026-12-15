"""Create a CosyVoice voice ID from an authorized WAV sample. Run from repo root."""
import argparse
import sys
import time
from dataclasses import replace
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from wechat_agent.config import AgentConfig
from wechat_agent.core.voice_profile import binding_path, bind_voice
from wechat_agent.providers.dashscope_voice import DashScopeVoice, VoiceError


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("sample", type=Path, nargs="?")
    actions.add_argument("--bind", metavar="VOICE_ID", help="绑定已有的百炼复刻音色")
    actions.add_argument("--reset", action="store_true", help="恢复人设文件中的音色")
    actions.add_argument("--delete", metavar="VOICE_ID", help="永久删除指定云端复刻音色")
    parser.add_argument("--persona", help="绑定到指定人设，如 klee")
    parser.add_argument("--confirm-delete", action="store_true")
    parser.add_argument("--authorized", action="store_true",
                        help="Confirm permission to upload this voice to Alibaba Cloud for cloning")
    args = parser.parse_args()
    cfg = AgentConfig.from_env(ROOT / ".env")
    cfg = replace(cfg, personas_dir=ROOT / cfg.personas_dir)
    if args.persona:
        path = binding_path(cfg, args.persona)
        if not any((cfg.personas_dir / (args.persona + ext)).is_file() for ext in (".md", ".txt")):
            parser.error("找不到人设")
    elif args.reset or args.bind:
        parser.error("需要指定 --persona")
    if args.reset:
        path.unlink(missing_ok=True)
        print("已恢复人设默认音色。")
        return
    if args.sample and not args.authorized:
        parser.error("仅可上传获授权的样本，请明确确认 --authorized")
    if args.delete and (not args.confirm_delete or args.persona):
        parser.error("删除仅接受 --delete VOICE_ID --confirm-delete")
    if args.sample and args.sample.stat().st_size > 10_000_000:
        parser.error("请使用较短的 WAV 样本。")
    with httpx.Client(timeout=60, trust_env=False) as client:
        service = DashScopeVoice(client, cfg.dashscope_api_key)
        if args.delete:
            if any(p.read_text("utf8").strip() == args.delete for p in
                   (cfg.personas_dir / ".voices").glob("*.txt")):
                parser.error("音色仍绑定到人设，请先通过 --reset 解绑。")
            service.delete_voice(args.delete)
            print("已删除指定云端音色。")
            return
        voice_id = args.bind or service.enroll(args.sample.read_bytes())
        print("voice_id:", voice_id)
        for _ in range(60):
            status = service.voice_status(voice_id)
            if status == "OK":
                if args.persona:
                    bind_voice(cfg, args.persona, voice_id)
                    print("已绑定人设", args.persona)
                else:
                    print("音色可用，可将上面的 voice_id 写入角色配置。")
                return
            if status != "DEPLOYING":
                raise VoiceError("音色创建未完成，请查看百炼控制台。")
            time.sleep(1)
    raise SystemExit("音色仍在部署，请保留 voice_id 并稍后查询。")


if __name__ == "__main__":
    main()
