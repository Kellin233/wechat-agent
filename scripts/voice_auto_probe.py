"""Windows-only, single attempt to send a synthetic voice note to 文件传输助手.

Run without arguments to check controls. --send enables recording and delivery.
Uses wechatauto-replica 1.3.0.9 plus the dependencies of voice_wechat_probe.
"""
import argparse
import io
import sys
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from adapters.windows_wechat.voice import VoiceChat, send_clips

TARGET = "文件传输助手"


class FileHelper(VoiceChat):
    def __init__(self):
        from wechatauto.uia_driver import WeChatUIA

        ui = WeChatUIA()
        if not ui.open_chat(TARGET):
            raise RuntimeError("打开文件传输助手失败")
        super().__init__(ui, TARGET)


def main(send):
    desktop = FileHelper()
    desktop.prepare_button()
    if not send:
        print("已定位语音入口，未录音")
        return
    from voice_probe import synthesize_sample
    pcm, rate = synthesize_sample()
    out = io.BytesIO()
    with wave.open(out, "wb") as dst:
        dst.setparams((1, 2, rate, 0, "NONE", ""))
        dst.writeframes(pcm)
    send_clips(desktop, [out.getvalue()])
    print("已在文件传输助手中检测到新语音，请回听确认内容")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--send", action="store_true")
    main(parser.parse_args().send)
