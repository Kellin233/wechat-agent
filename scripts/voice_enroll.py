"""Create a CosyVoice voice ID from an authorized WAV sample. Run from repo root."""
import argparse
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from wechat_agent.config import AgentConfig
from wechat_agent.providers.dashscope_voice import DashScopeVoice, VoiceError


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample", type=Path)
    parser.add_argument("--authorized", action="store_true", required=True,
                        help="Confirm permission to upload this voice to Alibaba Cloud for cloning")
    args = parser.parse_args()
    cfg = AgentConfig.from_env(ROOT / ".env")
    if args.sample.stat().st_size > 10_000_000:
        parser.error("请使用较短的 WAV 样本。")
    with httpx.Client(timeout=60, trust_env=False) as client:
        service = DashScopeVoice(client, cfg.dashscope_api_key)
        voice_id = service.enroll(args.sample.read_bytes())
        print("voice_id:", voice_id)
        for _ in range(60):
            status = service.voice_status(voice_id)
            if status == "OK":
                print("音色可用，可将上面的 voice_id 写入角色配置。")
                return
            if status != "DEPLOYING":
                raise VoiceError("音色创建未完成，请查看百炼控制台。")
            time.sleep(1)
    raise SystemExit("音色仍在部署，请保留 voice_id 并稍后查询。")


if __name__ == "__main__":
    main()
