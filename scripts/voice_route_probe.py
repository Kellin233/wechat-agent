"""Test a Windows virtual audio cable in memory. Requires numpy and sounddevice."""
import argparse

import numpy as np
import sounddevice as sd


def check_route(label, speech=False):
    devices = [
        d for d in sd.query_devices()
        if sd.query_hostapis(d["hostapi"])["name"] == "Windows WASAPI"
        and label in d["name"] and not d["name"].startswith("CABLE In 16ch")
    ]
    inputs = [d for d in devices if d["max_input_channels"]]
    outputs = [d for d in devices if d["max_output_channels"]]
    if len(inputs) != 1 or len(outputs) != 1:
        raise SystemExit("Expected exactly one matching virtual input and output")
    mic, speaker = inputs[0], outputs[0]
    print(speaker["name"], "->", mic["name"], flush=True)
    rate = int(speaker["default_samplerate"])
    if rate != mic["default_samplerate"]:
        raise SystemExit("Different sample rates. Cannot test duplex mode.")
    # A short, low-volume sweep lets us detect the signal even with unknown latency.
    t = np.arange(rate // 2) / rate
    signal = (0.06 * np.hanning(len(t)) * np.sin(2*np.pi*(400*t + 1800*t*t))).astype("float32")
    if speech:
        from voice_probe import synthesize_sample
        pcm, source_rate = synthesize_sample()
        samples = np.frombuffer(pcm, dtype="<i2") / 32768
        positions = np.arange(0, len(samples), source_rate / rate)
        signal = np.interp(positions, np.arange(len(samples)), samples).astype("float32")
    frames = len(signal) + 2 * rate
    out = np.zeros((frames, 2), dtype="float32")
    out[rate//2:rate//2+len(signal)] = signal[:, None]
    recorded = sd.playrec(out, samplerate=rate, device=(mic["index"], speaker["index"]),
                          channels=min(2, mic["max_input_channels"]), blocking=True)
    reference = np.fft.rfft(signal, n=frames).conj()
    correlation = np.fft.irfft(np.fft.rfft(recorded, axis=0) * reference[:, None], axis=0)
    score = np.abs(correlation).max() / max(1e-8, np.linalg.norm(signal)*np.linalg.norm(recorded, axis=0).max())
    print(f"Signal match: {score:.3f}, input peak: {np.abs(recorded).max():.5f}")
    if not score >= 0.5:
        raise SystemExit("Virtual audio route not verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["网易虚拟音频设备", "VB-Audio Virtual Cable"],
                        default="网易虚拟音频设备")
    parser.add_argument("--speech", action="store_true", help="Use Windows Mandarin speech")
    args = parser.parse_args()
    check_route(args.device, args.speech)
