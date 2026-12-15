"""One-shot VB-CABLE test. User selects the chat and controls WeChat recording.
Requires pycaw, sounddevice, numpy and the dependencies of voice_probe.py.
"""
import argparse
import os
import time
import warnings

import numpy as np
import sounddevice as sd
from pycaw.pycaw import AudioSession, AudioUtilities, IAudioSessionControl2

from voice_probe import synthesize_sample


def active_sessions(manager):
    sessions = manager.GetSessionEnumerator()
    result = []
    for index in range(sessions.GetCount()):
        control = sessions.GetSession(index).QueryInterface(IAudioSessionControl2)
        session = AudioSession(control)
        if session.State == 1:
            result.append(session)
    return result


def prepare_audio():
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="COMError attempting to get property.*")
        cable, = [d for d in AudioUtilities.GetAllDevices()
                  if d.state.value == 1 and d.FriendlyName == "CABLE Output (VB-Audio Virtual Cable)"]
    manager = cable.AudioSessionManager
    devices = [d for d in sd.query_devices()
               if sd.query_hostapis(d["hostapi"])["name"] == "Windows WASAPI"]
    speaker, = [d for d in devices if d["name"] == "CABLE Input (VB-Audio Virtual Cable)"]
    if active_sessions(manager):
        raise SystemExit("虚拟麦克风已被占用，请先关闭其他录音。")
    pcm, rate = synthesize_sample()
    samples = np.frombuffer(pcm, dtype="<i2") / 32768
    output_rate = int(speaker["default_samplerate"])
    audio = np.interp(np.arange(0, len(samples), rate / output_rate),
                      np.arange(len(samples)), samples).astype("float32")
    return cable, speaker, audio, output_rate


def run(self_test):
    cable, speaker, audio, output_rate = prepare_audio()
    manager = cable.AudioSessionManager
    if self_test:
        devices = [d for d in sd.query_devices()
                   if sd.query_hostapis(d['hostapi'])['name'] == 'Windows WASAPI']
        mic, = [d for d in devices if d["name"] == cable.FriendlyName]
        with sd.InputStream(device=mic["index"], channels=1, samplerate=output_rate):
            time.sleep(0.3)
            sessions = active_sessions(manager)
            if len(sessions) != 1 or sessions[0].ProcessId != os.getpid():
                raise SystemExit("未能识别模拟录音会话")
            print("已识别本进程的虚拟麦克风会话")
        return

    input("请确认当前聊天是文件传输助手，微信麦克风已选 CABLE Output。按回车准备。")
    if active_sessions(manager):
        raise SystemExit("录音已经开始，取消测试。")
    print("请在 60 秒内按住微信录音键约 5 秒。程序只播放一次。", flush=True)
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        sessions = active_sessions(manager)
        if sessions:
            if len(sessions) != 1 or sessions[0].Process.name().lower() != "weixin.exe":
                raise SystemExit("无法确认微信独占虚拟麦克风，已取消。")
            time.sleep(0.2)
            if sessions[0].State != 1 or len(active_sessions(manager)) != 1:
                raise SystemExit("录音状态已改变，已取消。")
            sd.play(np.column_stack((audio, audio)), output_rate, device=speaker["index"],
                    blocking=True)
            print("测试语音播放完毕。")
            return
        time.sleep(0.05)
    raise SystemExit("等待微信录音超时，未播放。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    run(parser.parse_args().self_test)
