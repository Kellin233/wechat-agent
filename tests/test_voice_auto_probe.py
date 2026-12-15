from unittest.mock import Mock

import pytest

from adapters.windows_wechat.voice import RecordingUnresolved, VoiceChat, record_once, temporary_input


def test_restores_distinct_roles_after_failure():
    state = {"console": "headset", "calls": "usb"}
    with pytest.raises(RuntimeError, match="play"):
        with temporary_input("virtual", tuple(state), state.get, state.__setitem__):
            assert set(state.values()) == {"virtual"}
            raise RuntimeError("play")
    assert state == {"console": "headset", "calls": "usb"}


def test_partial_switch_restored():
    state = {"console": "headset", "calls": "usb"}

    def write(role, value):
        if role == "calls":
            raise OSError
        state[role] = value

    with pytest.raises(OSError):
        with temporary_input("virtual", tuple(state), state.get, write):
            pytest.fail("must not start")
    assert state == {"console": "headset", "calls": "usb"}


def test_chat_changed_before_recording():
    desktop = Mock()
    desktop.check_target.side_effect = [None, RuntimeError("chat changed")]
    play = Mock()
    with pytest.raises(RuntimeError, match="chat changed"):
        record_once(desktop, play)
    desktop.start_recording.assert_not_called()
    play.assert_not_called()


def test_cancel_on_playback_error():
    desktop = Mock()
    with pytest.raises(OSError):
        record_once(desktop, Mock(side_effect=OSError))
    desktop.cancel.assert_called_once()
    desktop.button.assert_not_called()


@pytest.mark.parametrize("confirmed", [False, True])
def test_single_attempt_even_if_unconfirmed(monkeypatch, confirmed):
    monkeypatch.setattr("adapters.windows_wechat.voice.time.sleep", lambda _: None)
    desktop = Mock()
    desktop.voice_ids.side_effect = [{1}] + [{1, 2} if confirmed else {1}] * 12
    play = Mock()
    if confirmed:
        record_once(desktop, play)
    else:
        with pytest.raises(RuntimeError, match="发送结果未知"):
            record_once(desktop, play)
    desktop.start_recording.assert_called_once()
    desktop.button.assert_called_once_with({"发送语音"})
    desktop.button.return_value.Click.assert_called_once()
    play.assert_called_once()

def test_wechat_42053_voice_entry():
    from scripts.voice_auto_probe import FileHelper
    desktop = FileHelper.__new__(FileHelper)
    desktop.auto = Mock()
    desktop.window = Mock()
    desktop.messages = Mock()
    desktop.messages.BoundingRectangle = Mock(left=0, right=600, bottom=300)
    entry = Mock(ControlTypeName="ButtonControl", Name="发语音", IsOffscreen=False,
                 IsEnabled=True, BoundingRectangle=Mock(top=310, left=500, right=540))
    desktop.auto.WalkControl.return_value = [(entry, 1)]
    desktop.check_target = Mock()
    desktop.prepare_button()
    assert desktop.entry is entry
    entry.Click.assert_not_called()


def test_wechat_42053_voice_receipt():
    from scripts.voice_auto_probe import FileHelper
    desktop = FileHelper.__new__(FileHelper)
    desktop.messages = Mock()
    row = Mock(Name='语音7"秒', ClassName="ListItem")
    row.GetRuntimeId.return_value = [1, 3]
    desktop.messages.GetChildren.return_value = [row]
    assert desktop.voice_ids() == {(1, 3)}


def test_chat_changed_during_playback():
    desktop = Mock()
    desktop.check_target.side_effect = [None, None, RuntimeError("chat changed")]
    with pytest.raises(RuntimeError, match="chat changed"):
        record_once(desktop, Mock())
    desktop.button.assert_not_called()
    desktop.cancel.assert_called_once()


def test_start_click_error_still_checks_for_leftover():
    desktop = Mock()
    desktop.start_recording.side_effect = OSError()
    with pytest.raises(OSError):
        record_once(desktop, Mock())
    desktop.finish_recording.assert_called_once()


def test_confirmed_bubble_still_checks_for_leftover():
    desktop = Mock()
    desktop.voice_ids.side_effect = [{1}, {1, 2}]
    record_once(desktop, Mock())
    desktop.finish_recording.assert_called_once()


def test_ambiguous_send_is_never_retried():
    desktop = Mock()
    send = desktop.button.return_value
    send.Click.side_effect = OSError("unknown result")
    with pytest.raises(OSError):
        record_once(desktop, Mock())
    send.Click.assert_called_once()
    desktop.cancel.assert_not_called()


@pytest.mark.parametrize("same", [True, False])
def test_cleanup_only_own_recorder(monkeypatch, same):
    monkeypatch.setattr("adapters.windows_wechat.voice.time.sleep", lambda _: None)
    chat = VoiceChat.__new__(VoiceChat)
    chat.check_target = Mock()
    entry = Mock(Name="发语音")
    cancel = Mock(Name="取消")
    cancel.GetRuntimeId.return_value = [1] if same else [2]
    chat.cancel_id = (1,)
    chat.cancel_clicked = False
    chat.buttons = Mock(side_effect=[[cancel]] * 4 + [[entry]])
    if same:
        chat.finish_recording()
        cancel.Click.assert_called_once()
    else:
        with pytest.raises(RecordingUnresolved):
            chat.finish_recording()
        cancel.Click.assert_not_called()


def test_stuck_popup_pauses_even_if_bubble_appears():
    desktop = Mock()
    desktop.voice_ids.side_effect = [{1}, {1, 2}]
    desktop.finish_recording.side_effect = RuntimeError("stuck")
    with pytest.raises(RecordingUnresolved):
        record_once(desktop, Mock())
    assert desktop.submitted


def test_start_click_took_effect_then_raised(monkeypatch):
    monkeypatch.setattr("adapters.windows_wechat.voice.time.sleep", lambda _: None)
    chat = VoiceChat.__new__(VoiceChat)
    chat.check_target = Mock()
    chat.voice_ids = Mock(return_value=set())
    chat.stop = None
    entry = Mock(Name="发语音")
    entry.Click.side_effect = OSError("UIA")
    cancel = Mock(Name="取消")
    cancel.GetRuntimeId.return_value = [8]
    chat.buttons = Mock(side_effect=[[entry], []] + [[cancel]] * 5 + [[entry]])
    with pytest.raises(OSError):
        record_once(chat, Mock())
    cancel.Click.assert_called_once()
