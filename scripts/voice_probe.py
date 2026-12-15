"""Offline Windows voice check. Requires pywin32 and pysilk-mod==1.6.4.

Uses a synthetic Mandarin sample only. No WeChat session or network access.
"""
import tempfile
import wave
from pathlib import Path

import pysilk
from win32com.client import Dispatch


def synthesize_sample():
    speaker = Dispatch("SAPI.SpVoice")
    voices = speaker.GetVoices("Language=804")
    if not voices.Count:
        raise RuntimeError("Install a Mandarin Chinese SAPI voice first")
    speaker.Voice = voices.Item(0)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "sample.wav"
        stream = Dispatch("SAPI.SpFileStream")
        stream.Format.Type = 18  # SAFT16kHz16BitMono
        stream.Open(str(path), 3)
        try:
            speaker.AudioOutputStream = stream
            speaker.Speak("你好，这是一条语音测试")
        finally:
            stream.Close()
        with wave.open(str(path), "rb") as audio:
            rate = audio.getframerate()
            if audio.getnchannels() != 1 or audio.getsampwidth() != 2:
                raise ValueError("Expected mono PCM16")
            pcm = audio.readframes(audio.getnframes())

    return pcm, rate


def main():
    pcm, rate = synthesize_sample()
    silk = pysilk.encode(pcm, sample_rate=rate)
    if not silk.startswith(b"\x02#!SILK_V3"):
        raise ValueError(f"Unexpected SILK header {silk[:10]!r}")
    decoded = pysilk.decode(silk, sample_rate=rate)
    duration = len(decoded) / (2 * rate)
    if not 1 <= duration <= 30 or abs(len(decoded) - len(pcm)) > rate // 5:
        raise ValueError("Unexpected decoded duration")
    if max(map(abs, memoryview(decoded).cast("h"))) < 100:
        raise ValueError("Decoded audio is silent")
    print(f"Offline SILK round trip OK: {rate} Hz, {duration:.2f}s, {len(silk)} bytes")


if __name__ == "__main__":
    main()
