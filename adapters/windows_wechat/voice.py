"""Native Windows WeChat voice notes. Import audio dependencies only on demand."""
import base64
import io
import re
import tempfile
import time
import wave
import xml.etree.ElementTree as ET
from contextlib import contextmanager
from pathlib import Path


def attach_voice(payload, msg, db, downloader, fetch_policy):
    """Select exact local or referenced audio in the current conversation only."""
    cid = payload["conversationId"]
    group = payload.get("isGroup", False)
    ref = ""
    if payload["rawMsgType"] not in ("语音", "voice"):
        raw = payload.get("rawPayload", "")
        if payload["rawMsgType"] in ("文本", "text") or "<refermsg" not in raw:
            return
        try:
            root = ET.fromstring(raw)
        except ET.ParseError:
            return
        card = root if root.tag == "appmsg" else root.find("appmsg")
        if card is None or card.findtext("type") != "57" or card.findtext("refermsg/type") != "34":
            return
        title = (card.findtext("title") or "").strip()
        if group and not payload.get("mentioned") and not title.startswith("/转文字"):
            return
        ref = (card.findtext("refermsg/svrid") or "").strip()
        payload["text"] = title
        payload["voiceReference"] = ref or "missing"
        if not ref.isdigit() or ref == "0":
            return
    try:
        policy = fetch_policy("POST", "/wechat/agent/voice-policy", {"conversationId": cid}, timeout=4)
        if not policy.get("input") or (group and not ref and not policy.get("all")):
            return
        if ref:
            msg = next((row for row in db.get_voice_rows(cid, limit=500)
                        if str(row.get("server_id")) == ref), None)
        if not msg or not msg.get("local_id"):
            return
        with tempfile.TemporaryDirectory() as folder:
            filename = downloader.download_voice(cid, int(msg["local_id"]), save_dir=folder,
                                                 shard=msg.get("shard"), to_wav=True)
            if not filename:
                return
            path = Path(filename)
            if path.suffix.lower() == ".silk":
                import pysilk
                pcm = pysilk.decode(path.read_bytes(), sample_rate=24000)
                out = io.BytesIO()
                with wave.open(out, "wb") as dst:
                    dst.setparams((1, 2, 24000, 0, "NONE", ""))
                    dst.writeframes(pcm)
                data = out.getvalue()
            else:
                data = path.read_bytes()
            if len(data) <= 4_500_000:
                payload["voiceBase64"] = base64.b64encode(data).decode("ascii")
    except Exception as exc:
        print("[voice:input]", type(exc).__name__, flush=True)


def active_sessions(manager):
    from pycaw.pycaw import AudioSession, IAudioSessionControl2
    sessions = manager.GetSessionEnumerator()
    result = []
    for index in range(sessions.GetCount()):
        control = sessions.GetSession(index).QueryInterface(IAudioSessionControl2)
        session = AudioSession(control)
        if session.State == 1:
            result.append(session)
    return result


@contextmanager
def temporary_input(device_id, roles, read, write):
    # Capture every role before the first write: Windows can link role changes.
    original = {role: read(role) for role in roles}
    try:
        for role in roles:
            if read(role) != device_id:
                write(role, device_id)
        if any(read(role) != device_id for role in roles):
            raise RuntimeError("虚拟麦克风切换失败")
        yield
    finally:
        failed = []
        for role, previous in original.items():
            try:
                if read(role) == device_id and previous != device_id:
                    write(role, previous)
            except Exception:
                failed.append(str(role))
        if failed:
            raise RecordingUnresolved(f"请手动检查默认麦克风，恢复失败 {failed}")


class RecordingUnresolved(RuntimeError):
    """Further desktop input is unsafe until the recorder is checked."""


def record_once(desktop, play):
    desktop.check_target()
    before = desktop.voice_ids()
    desktop.prepare_button()
    desktop.check_target()
    try:
        desktop.start_recording()
        try:
            play()
            desktop.check_target()
            desktop.check_active()
            send = desktop.button({"发送语音"})
            desktop.check_target()
            desktop.check_active()
        except BaseException:
            desktop.cancel()
            raise
        desktop.submitted = True
        send.Click(simulateMove=False)
        for _ in range(12):
            if desktop.voice_ids() - before:
                return
            time.sleep(0.25)
        raise RuntimeError("未检测到新增语音气泡，发送结果未知，请勿自动重试")
    finally:
        try:
            desktop.finish_recording()
        except Exception as exc:
            raise RecordingUnresolved("无法确认录音已关闭，请检查微信录音状态") from exc


class VoiceChat:
    def __init__(self, ui, target):
        import uiautomation as auto
        self.auto = auto
        self.ui = ui
        self.target = target
        self.submitted = False
        self.stop = None
        self.window = self.ui._win
        self.check_target()
        self.messages = self.ui._message_list()
        if self.messages is None:
            raise RuntimeError("无法定位聊天消息列表")

    def check_target(self):
        if self.auto.GetForegroundControl().NativeWindowHandle != self.window.NativeWindowHandle:
            raise RuntimeError("微信不在前台")
        if self.ui.current_chat() != self.target or not self.target:
            raise RuntimeError("无法确认目标会话，停止操作")

    def voice_ids(self):
        return {
            tuple(row.GetRuntimeId()) for row in self.messages.GetChildren()
            if re.fullmatch(r'语音\d+"秒', row.Name) or "Voice" in row.ClassName
        }

    def buttons(self, names):
        area = self.messages.BoundingRectangle
        matches = []
        for control, _ in self.auto.WalkControl(self.window):
            if control.ControlTypeName != "ButtonControl" or control.Name.strip() not in names:
                continue
            rect = control.BoundingRectangle
            if (control.IsEnabled and not control.IsOffscreen and rect.top >= area.bottom
                    and area.left <= rect.left < rect.right <= area.right):
                matches.append(control)
        return matches

    def button(self, names):
        matches = self.buttons(names)
        if len(matches) != 1:
            raise RuntimeError(f"输入区 {names} 匹配到 {len(matches)} 个按钮，停止操作")
        return matches[0]

    def prepare_button(self):
        self.entry = self.button({"发语音"})

    def check_active(self):
        if self.stop is not None and self.stop.is_set():
            raise RuntimeError("录音已停止")

    def start_recording(self):
        self.cancel_id = None
        self.cancel_clicked = False
        if self.buttons({"取消", "发送语音"}):
            raise RecordingUnresolved("微信已有录音，请先检查微信")
        self.check_target()
        self.check_active()
        click_error = None
        try:
            self.entry.Click(simulateMove=False)
        except Exception as exc:
            click_error = exc
        for _ in range(10):
            self.check_target()
            buttons = self.buttons({"取消"})
            if len(buttons) == 1:
                self.cancel_id = tuple(buttons[0].GetRuntimeId())
                if click_error:
                    raise click_error
                return
            time.sleep(.05)
        raise RuntimeError("未确认录音控件")

    def cancel(self):
        self.check_target()
        button = self.button({"取消"})
        if not self.cancel_id or tuple(button.GetRuntimeId()) != self.cancel_id or self.cancel_clicked:
            raise RecordingUnresolved("无法确认录音归属")
        self.check_target()
        self.cancel_clicked = True
        button.Click(simulateMove=False)

    def finish_recording(self):
        for attempt in range(8):
            self.check_target()
            controls = self.buttons({"发语音", "发送语音", "取消"})
            names = [b.Name.strip() for b in controls]
            if names == ["发语音"]:
                return
            if attempt == 2 and "取消" in names and not self.cancel_clicked:
                self.cancel()
            time.sleep(.1)
        raise RecordingUnresolved("录音浮窗未关闭")


def send_clips(desktop, clips):
    # The adapter dispatches on a worker thread. Audio endpoint access needs COM.
    import pythoncom
    pythoncom.CoInitialize()
    try:
        _send_clips(desktop, clips)
    finally:
        pythoncom.CoUninitialize()


def _send_clips(desktop, clips):
    import win32api
    import win32event
    import winerror
    import numpy as np
    import sounddevice as sd
    from pycaw.constants import ERole
    from pycaw.pycaw import AudioUtilities

    lock = win32event.CreateMutex(None, False, r"Local\WechatAgentVoiceProbe")
    if win32api.GetLastError() == winerror.ERROR_ALREADY_EXISTS:
        raise RuntimeError("另一个语音任务正在运行")
    try:
        inputs = AudioUtilities.GetAllDevices(data_flow=1, device_state=1)
        if any(active_sessions(d.AudioSessionManager) for d in inputs):
            raise RuntimeError("麦克风正在使用")
        cable, = [d for d in inputs if d.FriendlyName == "CABLE Output (VB-Audio Virtual Cable)"]
        speaker, = [d for d in sd.query_devices()
                    if sd.query_hostapis(d["hostapi"])["name"] == "Windows WASAPI"
                    and d["name"] == "CABLE Input (VB-Audio Virtual Cable)"]
        rate = int(speaker["default_samplerate"])
        manager = cable.AudioSessionManager

        def play():
            deadline = time.monotonic() + 2
            while time.monotonic() < deadline:
                sessions = active_sessions(manager)
                if sessions:
                    if len(sessions) != 1 or sessions[0].ProcessId != desktop.window.ProcessId:
                        raise RuntimeError("虚拟麦克风被其他进程占用")
                    time.sleep(0.15)
                    if sessions[0].State != 1 or len(active_sessions(manager)) != 1:
                        raise RuntimeError("录音会话变化")
                    sd.play(np.column_stack((audio, audio)), rate, device=speaker["index"],
                            blocking=False)
                    try:
                        while sd.get_stream().active:
                            if getattr(desktop, "stop", None) is not None and desktop.stop.is_set():
                                raise RuntimeError("录音已停止")
                            time.sleep(.05)
                        sd.wait()
                    finally:
                        sd.stop()
                    time.sleep(0.15)
                    if sessions[0].State != 1 or len(active_sessions(manager)) != 1:
                        raise RuntimeError("录音中断")
                    return
                time.sleep(0.025)
            raise RuntimeError("没有检测到微信使用虚拟麦克风")

        roles = (ERole.eConsole, ERole.eMultimedia, ERole.eCommunications)
        enum = AudioUtilities.GetDeviceEnumerator()

        def read(role):
            return enum.GetDefaultAudioEndpoint(1, role.value).GetId()

        def write(role, device):
            AudioUtilities.SetDefaultDevice(device, [role])

        with temporary_input(cable.id, roles, read, write):
            if active_sessions(manager):
                raise RuntimeError("虚拟麦克风正在使用")
            for clip in clips:
                with wave.open(io.BytesIO(clip)) as src:
                    if src.getsampwidth() != 2 or src.getnchannels() != 1:
                        raise ValueError("Expected mono PCM16")
                    pcm = np.frombuffer(src.readframes(src.getnframes()), dtype="<i2") / 32768
                    source_rate = src.getframerate()
                if not 0 < len(pcm) <= source_rate * 30:
                    raise ValueError("Invalid voice length")
                positions = np.arange(0, len(pcm), source_rate / rate)
                audio = np.interp(positions, np.arange(len(pcm)), pcm).astype("float32")
                record_once(desktop, play)
    finally:
        lock.Close()
