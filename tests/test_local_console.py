"""Exercise the local console without real credentials, sessions or paid requests."""
import io
import json
import shutil
import threading
import time
import wave
from contextlib import contextmanager
from copy import deepcopy
from unittest.mock import Mock

import httpx
import pytest

from scripts import local_console as ui, voice_test_local
from wechat_agent.types import LLMResponse


@pytest.fixture
def panel(tmp_path, monkeypatch):
    people = tmp_path / "personas"
    people.mkdir()
    for name in ("assistant.md", "klee.md", "keqing.md"):
        shutil.copy(ui.ROOT / "personas" / name, people)
    monkeypatch.setattr(ui, "DATA", tmp_path / "test-panel")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "dummy-deepseek")
    monkeypatch.setattr(ui.AgentConfig, "from_env", lambda path: ui.AgentConfig(
        data_dir=tmp_path / "original", personas_dir=people, dashscope_api_key="dummy-dashscope"))
    monkeypatch.setattr(ui, "startup", Mock(side_effect=AssertionError("No registry access")))
    wx = Mock(wxid="wxid_self")
    wx.get_groups.return_value = [{"username": "123@chatroom", "name": "模拟群"}]
    wx.search_contact.return_value = [{"username": "wxid_test", "remark": "测试好友", "nick_name": "朋友"}]
    monkeypatch.setattr(voice_test_local, "existing_session", lambda: wx)
    monkeypatch.setattr(ui.OpenAICompatProvider, "chat", lambda *a, **kw: LLMResponse(content="独立测试回复"))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as out:
        out.setparams((1, 2, 16000, 0, "NONE", ""))
        out.writeframes(bytes(32000))

    def fake_tts(self, text, voice, *args, **kwargs):
        self.used_voice = voice
        return buf.getvalue()

    monkeypatch.setattr(ui.DashScopeVoice, "synthesize", fake_tts)
    monkeypatch.setattr(ui.DashScopeVoice, "enroll", lambda *args: "fake-klee-D")
    monkeypatch.setattr(ui.DashScopeVoice, "voice_status", lambda *args: "OK")
    p = ui.Panel()
    yield p
    p.db.close()


@contextmanager
def local_http(panel, monkeypatch):
    server = ui.make_server(panel, "test-only", port=0)
    url = f"http://127.0.0.1:{server.server_port}"
    monkeypatch.setattr(ui, "URL", url)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        yield url
    finally:
        server.shutdown()
        server.server_close()
        t.join(3)


def test_console_access(panel, monkeypatch):
    with local_http(panel, monkeypatch) as url, httpx.Client(base_url=url, trust_env=False) as c:
        assert c.get("/").status_code == 200
        assert c.get("/../access").status_code == 404
        assert c.post("/api/load", json={}).status_code == 403
        c.headers["Authorization"] = "Bearer test-only"
        assert c.post("/api/load", headers={"Origin": "https://example.org"}, json={}).status_code == 403
        r = c.post("/api/load", json={})
        assert "dummy-" not in r.text and r.json()["summary"]["state"] == "stopped"
        assert c.post("/api/start", json={}).status_code == 400


def test_whitelist_and_save(panel):
    settings = deepcopy(panel.settings)
    settings["peers"] = [dict(id="123@chatroom", name="模拟群", persona="klee", enabled=True,
                              all=False, voice=True, asr=False, daily="1", monthly="8")]
    with pytest.raises(ValueError):
        panel.dispatch("save", {"settings": settings})
    panel.dispatch("search", {"query": "模拟群"})
    panel.dispatch("save", {"settings": settings})
    panel.dispatch("reload", {})
    assert panel.settings["account"] == "wxid_self"
    assert "123@chatroom" in json.loads(panel.cfg.group_budgets)
    wx = voice_test_local.existing_session()
    assert set(ui.verified(wx, panel.settings)) == {"123@chatroom"}
    wx.get_groups.return_value.append({"username": "456@chatroom", "name": "模拟群"})
    with pytest.raises(ValueError):
        ui.verified(wx, panel.settings)
    wx.wxid = "wxid_other"
    with pytest.raises(ValueError):
        ui.verified(wx, panel.settings)


def test_simulation_isolated(panel):
    assert panel.simulate({"persona": "klee", "text": "你好"})["text"] == "独立测试回复"
    with panel.db.read() as conn:
        for table in ("turns", "inbound_events", "outbound_commands"):
            assert conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0] == 0
    assert list(panel.settings["profiles"]) == ["klee", "keqing"]
    assert panel.audio({"persona": "keqing", "emotion": "happy"})["voice"] == "longanhuan"
    with pytest.raises(ValueError):
        panel.dispatch("enroll", {"persona": "klee", "authorized": False})


@pytest.mark.parametrize("persona", ["klee", "keqing"])
def test_locked_voice_never_silently_uses_system_voice(panel, persona):
    from wechat_agent.providers.dashscope_voice import VoiceError
    ui.bind_voice(panel.cfg, persona, "clone-" + persona)
    profile = ui.load_profile(panel.cfg, persona)
    service = Mock()
    service.synthesize.side_effect = VoiceError("HTTP 404 VoiceNotFound")
    with pytest.raises(VoiceError):
        profile.render(service, "测试", "happy")
    service.synthesize.assert_called_once()
    assert service.synthesize.call_args.args[1] == "clone-" + persona


def test_multiple_searches_before_save(panel):
    wx = voice_test_local.existing_session()
    contacts = wx.search_contact.return_value
    wx.search_contact.return_value = []
    panel.dispatch("search", {"query": "模拟群"})
    wx.search_contact.return_value = contacts
    second = panel.dispatch("search", {"query": "好友"})
    assert "123@chatroom" not in second["items"]
    settings = deepcopy(panel.settings)
    settings["peers"] = [dict(id=cid, name=name, persona="klee", enabled=True,
                              all=False, voice=True, asr=False)
                         for cid, name in (("123@chatroom", "模拟群"), ("wxid_test", "测试好友"))]
    panel.dispatch("save", {"settings": settings})
    assert set(ui.verified(wx, panel.settings)) == {"123@chatroom", "wxid_test"}
    with pytest.raises(ValueError):
        panel.dispatch("save", {"settings": dict(settings, daily="-1")})
    assert panel.cfg.budget_daily == "5"


def test_gateway_limits_both_friends_and_groups(panel):
    rt = ui.runtime(panel.cfg, panel.db)
    rt.set_group_enabled("123@chatroom", True)
    rt.handle_event = Mock()
    peers = frozenset(("123@chatroom", "wxid_test", "wxid_friend"))
    server = ui.make_http_server(rt, host="127.0.0.1", port=0, allowed_peers=peers)
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    try:
        with httpx.Client(base_url=f"http://127.0.0.1:{server.server_port}", trust_env=False,
                          headers={"Authorization": "Bearer " + panel.cfg.agent_token}) as client:
            def post(cid, sender, group=False):
                return client.post("/wechat/agent/events", json={"conversationId": cid, "senderId": sender,
                                   "isGroup": group, "text": "测试"}).status_code
            assert post("wxid_other", "wxid_other") == 403
            assert post("wxid_test", "wxid_friend") == 403
            assert post("other@chatroom", "wxid_other", True) == 403
            assert post("123@chatroom", "123@chatroom", True) == 403
            assert not rt.handle_event.called
            assert post("wxid_test", "wxid_test") == 200
            assert post("wxid_friend", "wxid_friend") == 200
            assert post("123@chatroom", "wxid_other", True) == 200
    finally:
        server.shutdown()
        server.server_close()
        th.join(3)
        rt.provider.close()
    assert rt.handle_event.call_count == 3


@pytest.mark.skipif(ui.sys.platform != "win32", reason="Windows TLS loader")
def test_tls_preserves_trust_roots_and_custom_environment(monkeypatch):
    import certifi
    import ssl
    expected = ssl.create_default_context(cafile=certifi.where())
    ctx = ui.client_verify(trust_env=False)
    assert ctx.check_hostname and ctx.verify_mode == ssl.CERT_REQUIRED
    assert set(ctx.get_ca_certs(True)) == set(expected.get_ca_certs(True))
    monkeypatch.setenv("SSL_CERT_FILE", "custom.pem")
    assert ui.client_verify() is True


@pytest.mark.skipif(ui.sys.platform != "win32", reason="Windows worker control pipe")
def test_controller_pipe_allows_native_import_and_detects_close():
    import subprocess
    pytest.importorskip("win32pipe")
    pytest.importorskip("numpy")
    script = """
import threading, time
from scripts.local_console import watch_controller
stop = threading.Event()
threading.Thread(target=watch_controller, args=(stop,), daemon=True).start()
time.sleep(.2)
import numpy
print('ready', flush=True)
assert stop.wait(10)
"""
    with subprocess.Popen([ui.sys.executable, "-c", script], cwd=ui.ROOT,
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as child:
        ready = threading.Event()

        def read():
            if child.stdout.readline().strip() == b"ready":
                ready.set()

        reader = threading.Thread(target=read, daemon=True)
        reader.start()
        try:
            assert ready.wait(6)
            assert child.poll() is None
        finally:
            child.stdin.close()
        assert child.wait(timeout=3) == 0
        reader.join(1)


def test_progress_tracks_middle_message_without_chat_content(panel):
    progress = ui.Progress()
    progress.report("正在录音", 1)
    panel.state = "running"
    progress.update("private-id", "收到消息")
    progress.update("private-id", "生成回复")
    progress.update("private-id", "等待发送", ["a", "b", "c"])
    with panel.db.transaction() as conn:
        conn.executemany("INSERT INTO outbound_commands(command_id, conversation_id, status, created_at, updated_at) "
                         "VALUES (?, 'test', ?, ?, ?)", [(i, s, time.time(), time.time()) for i, s in
                                                        (("a", "sent"), ("b", "inflight"), ("c", "sent"))])
    activity = panel.summary()["activity"]
    assert "private-id" not in str(activity)
    assert activity["events"][0]["steps"][-1][0] == "正在录音"
    with panel.db.transaction() as conn:
        conn.execute("UPDATE outbound_commands SET status='sent' WHERE command_id='b'")
    activity = panel.summary()["activity"]
    assert activity["events"][0]["steps"][-1][0] == "发送成功"
    assert activity["average"] >= 0


def seed_log(panel, count=1):
    now = time.time()
    with panel.db.transaction() as c:
        for i in range(count):
            c.execute("INSERT INTO normalized_messages(event_id,scope_id,sender_id,sender_name,content,source_time,created_at) "
                      "VALUES (?,'group:123@chatroom','wxid_alice','小雨','<b>测试</b>',?,?)", (str(i),now,now))
            c.execute("INSERT INTO outbound_commands(command_id,conversation_id,kind,text,status,created_at,updated_at) "
                      "VALUES (?,'123@chatroom','voice','我听到了','sent',?,?)", (str(i),now,now))
            c.execute("INSERT INTO outbound_senders VALUES (?,'wxid_self','大号','klee')", (str(i),))


def test_log_pagination_and_scope(panel):
    seed_log(panel, 12)
    assert not panel.summary()["recent"]
    page = panel.summary(records=True)
    last = page["recent"][-1]
    second = panel.summary(records=True, before=[last["created_at"],last["seq"]])
    assert page["more"] and not second["more"]
    rows = page["recent"] + second["recent"]
    assert len(rows) == len({r["seq"] for r in rows}) == 24
    assert {(r["direction"],r["sender_name"],r["text"]) for r in rows} == {
        ("in","小雨","<b>测试</b>"), ("out","大号","我听到了")}
    assert not panel.summary(records=True, conversation="wxid_other")["recent"]


def test_same_port_cannot_replace_console_token(panel):
    with ui.make_server(panel, "first", port=0) as server:
        with pytest.raises(OSError):
            with ui.make_server(panel, "second", port=server.server_port):
                pass


def test_start_failure_releases_worker_before_exit(panel, monkeypatch):
    panel.settings.update(account="wxid_self", peers=[{"enabled": True, "id": "wxid_test"}])
    process = Mock()
    process.poll.return_value = None
    monkeypatch.setattr(ui, "subprocess", Mock(Popen=Mock(return_value=process)))
    panel.control("start")
    (ui.DATA / "status").write_text("微信桌面控制未就绪", encoding="utf8")
    result = panel.dispatch("state", {})
    assert result["error"] == "微信桌面控制未就绪"
    assert result["state"] == "stopping"
    process.stdin.close.assert_called()
    process.poll.return_value = 1
    assert panel.dispatch("state", {})["state"] == "stopped"
    assert panel.error == result["error"]


def test_start_timeout_closes_control_pipe(panel, monkeypatch):
    panel.settings.update(account="wxid_self", peers=[{"enabled": True, "id": "wxid_test"}])
    process = Mock()
    process.poll.return_value = None
    monkeypatch.setattr(ui, "subprocess", Mock(Popen=Mock(return_value=process)))
    panel.control("start")
    panel.started_at -= 31
    panel.refresh()
    assert panel.state == "stopping" and "超时" in panel.error
    process.stdin.close.assert_called()


def test_control_lifecycle(panel, monkeypatch):
    panel.settings.update(account="wxid_self", peers=[{"enabled": True, "id": "wxid_test"}])
    process = Mock()
    process.poll.return_value = None
    monkeypatch.setattr(ui, "subprocess", Mock(Popen=Mock(return_value=process)))
    for action, expected in (("pause", "paused"), ("stop", "stopped")):
        process.poll.return_value = None
        assert panel.dispatch("start", {})["state"] == "starting"
        (ui.DATA / "status").write_text("running", encoding="utf8")
        assert panel.dispatch("state", {})["state"] == "running"
        with pytest.raises(ValueError):
            panel.dispatch("save", {"settings": panel.settings})
        panel.dispatch(action, {})
        assert process.stdin.close.called
        process.poll.return_value = 0
        assert panel.dispatch("state", {})["state"] == expected


def test_console_legacy_worker_poll(panel, monkeypatch):
    pw = pytest.importorskip("playwright.sync_api")
    original = panel.dispatch

    def legacy(action, args):
        data = original(action, args)
        if action in ("load", "state"):
            data.pop("people", None)
            data.pop("library", None)
            summary = data.get("summary", data)
            summary.pop("counts", None)
            summary.pop("breakdown", None)
            summary["state"] = "running"
        return data

    monkeypatch.setattr(panel, "dispatch", legacy)
    with local_http(panel, monkeypatch) as url, pw.sync_playwright() as runner:
        browser = runner.chromium.launch(channel="msedge", headless=True)
        page = browser.new_page()
        page.set_default_timeout(5000)
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(url + "/#test-only")
        page.locator("#activity").wait_for()
        page.locator("#activity").evaluate("el => el.remove()")
        page.locator("#activity").wait_for()
        for i in (2, 4, 5, 0):
            page.locator(f'[data-act="tab{i}"]').click()
            assert "null" not in page.locator("#notice").inner_text()
        assert not errors
        browser.close()


def test_console_browser(panel, monkeypatch, tmp_path):
    """Optional local Edge test. Use the Playwright Python package on Windows."""
    pw = pytest.importorskip("playwright.sync_api")
    with local_http(panel, monkeypatch) as url, pw.sync_playwright() as runner:
        browser = runner.chromium.launch(channel="msedge", headless=True)
        page = browser.new_page(viewport={"width": 1280, "height": 900})
        page.set_default_timeout(10000)
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.route("**/*", lambda r: r.continue_() if r.request.url.startswith(url + "/") else r.abort())
        page.goto(url + "/#test-only")
        def click(name):
            page.get_by_role("button", name=name, exact=True).click()
        def visible(text):
            page.get_by_text(text, exact=True).first.wait_for()
        def save():
            click("保存设置")
            page.locator("#save").wait_for(state="hidden")

        visible("自动回复已停止")
        click("配置会话")
        page.locator("#query").fill("模拟群")
        click("搜索微信")
        page.locator('[data-act="add1"]').click()
        page.locator('[data-path="peers.0.enabled"]').check()
        save()
        click("权限管理")
        voice_test_local.existing_session().get_groups.return_value[0]["members"] = [
            {"username": "wxid_guest", "room_nick": "测试群友"}]
        click("读取微信成员")
        click("授予权限")
        click("确认")
        click("收回")
        click("确认")
        visible("暂无授权")
        click("人设与音色")
        with page.expect_download() as wav:
            page.get_by_role("link", name="下载 WAV").click()
        assert wav.value.path().read_bytes() == (ui.ROOT / "personas/samples/klee-D.wav").read_bytes()
        click("复刻并绑定 D 版")
        click("确认")
        visible("可莉 D 版")
        click("开心 ▷")
        page.locator("audio").wait_for()
        assert page.locator('[data-path="selected"] option').all_text_contents() == ["可莉", "刻晴"]
        page.locator('[data-path="selected"]').select_option("keqing")
        click("日常 ▷")
        page.locator("audio").wait_for()
        assert "龙安欢" in page.locator("#player").inner_text()
        page.locator("#voiceid").fill("fake-voice")
        click("检查并绑定")
        visible("刻晴 · 复刻音色")
        assert page.locator('[data-path$="voice_id"],[data-path$="voice_role"]').count() == 0
        click("日常 ▷")
        page.locator("#player audio").wait_for()
        assert "刻晴 · 复刻音色" in page.locator("#player").inner_text()
        page.locator("summary").filter(has_text="管理音色绑定").click()
        # Delay reset so that its response arrives after switching to simulation.
        delayed = threading.Event()
        original = panel.dispatch
        def dispatch(action, args):
            if action == "reset":
                delayed.wait(5)
            return original(action, args)
        monkeypatch.setattr(panel, "dispatch", dispatch)
        click("恢复默认音色")
        click("模拟聊天")
        page.locator("#message").fill("今天天气如何")
        with page.expect_response("**/api/reset"):
            delayed.set()
        assert page.locator("#message").input_value() == "今天天气如何"
        with page.expect_response("**/api/simulate") as result:
            click("生成回复")
        assert result.value.json()["text"] == "独立测试回复"
        visible("独立测试回复")
        click("清空")
        click("费用与预算")
        page.locator('[data-path="daily"]').fill("3.5")
        page.locator('[data-path="daily"]').blur()
        save()
        page.locator('[data-path="by"]').select_option("会话")
        page.locator('[data-path="period"]').select_option("今天")
        page.locator("#report").filter(has_text="3.5").wait_for()
        seed_log(panel)
        click("运行记录")
        visible("全部会话")
        click("模拟群")
        page.locator("#messages").filter(has_text="<b>测试</b>").wait_for()
        page.locator(".incoming").filter(has_text="小雨").wait_for()
        page.locator(".outgoing").filter(has_text="大号 · 可莉").filter(has_text="我听到了").wait_for()
        assert page.locator("#messages b").count() == 0
        click("系统设置")
        page.get_by_label("B 站 · 分").fill("15")
        page.get_by_label("B 站 · 秒").fill("7")
        page.get_by_label("发送上限（MB）").fill("50")
        click("应用视频设置")
        visible("控制台设置")
        assert not page.locator("#save").is_visible()
        click("运行概览")
        click("系统设置")
        assert page.get_by_label("B 站 · 秒").input_value() == "7"
        assert page.get_by_label("发送上限（MB）").input_value() == "50"
        click("恢复视频默认值")
        click("确认")
        visible("环境默认值")
        page.locator('[data-path="dark"]').check()
        assert page.locator("body").get_attribute("class") == "dark"
        with page.expect_download() as download:
            click("导出设置")
        data = download.value.path().read_text("utf8")
        assert "dummy-" not in data and "wxid" not in data
        page.locator("#importfile").set_input_files(dict(name="config.json", mimeType="application/json", buffer=data.encode()))
        save()
        click("运行概览")
        click("启动回复")
        click("取消")
        assert panel.process is None
        progress = ui.Progress()
        progress.report("已连接", 1)
        progress.update("event", "收到消息")
        progress.update("event", "生成回复")
        panel.state = "running"
        page.reload()
        visible("消息处理进度")
        page.locator("#activity").filter(has_text="生成回复").wait_for()
        click("运行记录")
        progress.report("发送已暂停，请检查微信录音和麦克风后重新启动", 1)
        page.locator("#notice").filter(has_text="检查微信录音").wait_for()
        visible("收发消息")
        page.set_viewport_size({"width": 390, "height": 844})
        for i in range(8):
            page.locator(f'[data-act="tab{i}"]').click()
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), i
        browser.close()
        assert not errors


def test_migration_backs_up_and_never_replays_or_grants(tmp_path):
    from contextlib import closing
    from wechat_agent.storage.console_migration import open_shared
    src, dst = tmp_path / "console/agent.db", tmp_path / "agent.db"
    for path, name in ((src, "klee"), (dst, "assistant")):
        with closing(ui.Database(path)) as db, db.transaction() as c:
            c.execute("INSERT INTO scopes(scope_id,scope_type,conversation_id,persona,enabled,updated_at) "
                      "VALUES ('group:g','group','g',?,?,0)", (name, int(path == src)))
            c.execute("INSERT INTO member_grants VALUES('group:g',?,'group_mod','admin',0)", (name,))
            c.execute("INSERT INTO memory_items(scope_id,subject_id,category,content,created_at,updated_at) "
                      "VALUES('group:g','one','pref',?,1,1)", (name,))
            c.execute("INSERT INTO outbound_commands(command_id,conversation_id,status,created_at,updated_at) "
                      "VALUES(?,'g','pending',0,0)", (name,))
            c.execute("INSERT INTO turns VALUES(1,?,'group:g',1,'one','name','[]',1)", (name,))
    for _ in range(2):
        with closing(open_shared(dst, src, "")) as db, db.read() as c:
            assert tuple(c.execute("SELECT persona,enabled FROM scopes").fetchone()) == ("klee", 0)
            assert [r[0] for r in c.execute("SELECT user_id FROM member_grants")] == ["assistant"]
            assert c.execute("SELECT count(*) FROM memory_items").fetchone()[0] == 2
            assert c.execute("SELECT count(*) FROM turns").fetchone()[0] == 2
            assert dict(c.execute("SELECT command_id,status FROM outbound_commands")) == {
                "klee": "failed", "assistant": "pending"}
    assert len(list((src.parent / "backups").glob("*/*.db"))) == 2


def test_full_registry_and_models(panel):
    from dataclasses import replace
    from wechat_agent.tools.all import register_all_tools
    from wechat_agent.core.tools import ToolRegistry
    cfg = ui.configured(replace(panel.base, provider="openai_compat", openai_model="custom", planner_model="plan"),
                        dict(panel.settings, model="environment", voiceEnabled=False))
    assert cfg.openai_model == "custom" and cfg.planner_model == "plan"
    rt = ui.runtime(cfg, panel.db)
    try:
        expected = ToolRegistry()
        register_all_tools(expected, config=cfg)
        assert {s.name for s in rt.registry.all_specs()} == {s.name for s in expected.all_specs()}
        assert not rt.speech.enabled("dm:test", "input") and not rt.speech.enabled("dm:test", "output")
        assert rt.planner_provider is not rt.provider
    finally:
        ui.close_providers(rt)


def test_permissions_and_simulated_admin(panel, monkeypatch, tmp_path):
    monkeypatch.setattr(ui, "ROOT", tmp_path)
    monkeypatch.setattr(ui, "EXTERNAL_ADMIN", False)
    path = tmp_path / ".env"
    path.write_text("OTHER=one\nWECHAT_ADMIN_ID=old\n", "utf8")
    panel.dispatch("search", {"query": "测试好友"})
    panel.dispatch("admin", {"id": "wxid_test"})
    assert path.read_text("utf8") == "OTHER=one\nWECHAT_ADMIN_ID=wxid_test\n"
    assert panel.cfg.admin_user_id == "wxid_test"
    monkeypatch.setattr(ui, "EXTERNAL_ADMIN", True)
    with pytest.raises(ValueError):
        panel.dispatch("admin", {"id": ""})
    result = panel.simulate(dict(persona="klee", text="/关群", group=True, admin=True))
    assert "关闭" in result["text"]
    with panel.db.read() as c:
        assert c.execute("SELECT count(*) FROM scopes").fetchone()[0] == 0


def test_managed_commands_sync_and_reminders(panel):
    from wechat_agent.core.scheduler import fire_due_reminders
    from dataclasses import replace
    from wechat_agent.types import InboundEvent
    panel.settings["account"] = "wxid_self"
    peers = {"wxid_admin": {}}
    rt = ui.runtime(replace(panel.cfg, admin_user_id="wxid_admin"), panel.db)
    rt.manage_group = ui.group_controller(voice_test_local.existing_session(), panel.db, panel.settings, peers)
    rt.allowed_peers = peers
    try:
        def cmd(i, text):
            return rt.handle_event(InboundEvent(str(i), "wxid_admin", False, "wxid_admin", "管理员", text))
        assert "开启" in cmd(1, "/开群 模拟群").reply_text
        assert "123@chatroom" in peers
        assert panel.dispatch("state", {})["peers"][0]["enabled"]
        assert "关闭" in cmd(2, "/关群 模拟群").reply_text
        assert not panel.dispatch("state", {})["peers"][0]["enabled"]
        with panel.db.transaction() as c:
            c.execute("INSERT INTO reminders(scope_id,conversation_id,creator_id,content,trigger_at,created_at,updated_at) "
                      "VALUES('group:123@chatroom','123@chatroom','user','test',1,1,1)")
        assert not fire_due_reminders(panel.db, allowed_peers=peers)
        cmd(3, "/开群 模拟群")
        assert len(fire_due_reminders(panel.db, allowed_peers=peers)) == 1
        assert not fire_due_reminders(panel.db, allowed_peers=peers)
    finally:
        ui.close_providers(rt)


def test_other_peer_queues_are_untouched(panel):
    from dataclasses import replace
    rt = ui.runtime(replace(panel.cfg, managed_console=True), panel.db)
    rt.allowed_peers = {"wxid_test": {}}
    try:
        with panel.db.transaction() as c:
            for cid in ("wxid_outside", "wxid_test"):
                c.execute("INSERT INTO outbound_commands(command_id,conversation_id,status,created_at,updated_at) "
                          "VALUES(?,?,'pending',1,1)", (cid, cid))
            c.execute("INSERT INTO outbound_commands(command_id,conversation_id,status,lease_until,created_at,updated_at) "
                      "VALUES('expired','wxid_outside','inflight',1,1,1)")
        assert rt.poll_next_outbound(0)["conversationId"] == "wxid_test"
        assert rt.poll_next_outbound(0) is None
        with panel.db.read() as c:
            assert dict(c.execute("SELECT command_id,status FROM outbound_commands WHERE conversation_id='wxid_outside'")) == {
                "wxid_outside": "pending", "expired": "inflight"}
    finally:
        ui.close_providers(rt)


def test_migration_account_mismatch_rolls_back(tmp_path):
    from contextlib import closing
    from wechat_agent.storage.console_migration import open_shared
    src, dst = tmp_path / "old.db", tmp_path / "new.db"
    with closing(ui.Database(src)) as db, db.transaction() as c:
        c.execute("INSERT INTO inbound_events(event_id,scope_id,received_at,account_id) VALUES('e','dm:a',1,'other')")
    with pytest.raises(ValueError, match="不同微信账号"):
        open_shared(dst, src, "self")
    with closing(ui.Database(dst)) as db, db.read() as c:
        assert c.execute("SELECT count(*) FROM inbound_events").fetchone()[0] == 0


def test_voice_off_keeps_text(panel):
    cfg = ui.configured(panel.base, dict(panel.settings, voiceEnabled=False))
    panel.cfg = cfg
    result = panel.simulate(dict(persona="klee", text="发条语音"))
    assert result["items"] == [{"kind": "text", "text": "独立测试回复"}]


def test_live_video_settings_are_atomic_and_isolated(panel, monkeypatch):
    monkeypatch.setattr(panel, "process", Mock())
    monkeypatch.setattr(panel, "refresh", Mock())
    restricted = ui.VideoPanel(panel.cfg)
    defaults = panel.dispatch("video", {})
    assert not defaults["overridden"]
    new = {**defaults["limits"], "bilibili_video_max_duration_s": 1379, "video_max_duration_s": 0}
    expected = {"overridden": True, "limits": new}
    assert panel.dispatch("video", {"limits": new}) == expected
    assert restricted.dispatch("video", {}) == expected
    assert restricted.dispatch("load", {}) == {"videoOnly": True}
    for action in ("history", "start", "save", "permissions", "report"):
        with pytest.raises(ValueError):
            restricted.dispatch(action, {})
    for bad in [{}, {**new, "agent_token": "bad"}, {**new, "video_target_mb": -1},
                {**new, "max_video_mb": True}, {**new, "video_send_max_mb": 201},
                {**new, "video_max_duration_s": "3"}, {**new, "bilibili_video_max_duration_s": 1801}]:
        with pytest.raises(ValueError):
            panel.dispatch("video", {"limits": bad})
    with pytest.raises(ValueError):
        panel.dispatch("video", {"reset": 1})
    assert panel.dispatch("video", {}) == expected
    assert restricted.dispatch("video", {"reset": True}) == defaults


def test_video_panel_http_is_restricted(panel, monkeypatch):
    with local_http(ui.VideoPanel(panel.cfg), monkeypatch) as url, httpx.Client(base_url=url, trust_env=False) as c:
        assert c.post("/api/video", json={}).status_code == 403
        c.headers["Authorization"] = "Bearer test-only"
        assert c.post("/api/video", headers={"Origin": "https://example.org"}, json={}).status_code == 403
        assert c.post("/api/load", json={}).json() == {"videoOnly": True}
        assert c.post("/api/state", json={}).status_code == 400
        assert c.post("/api/start", json={}).status_code == 400
        limits = c.post("/api/video", json={}).json()["limits"]
        limits["video_max_duration_s"] = 3600
        assert c.post("/api/video", json={"limits": limits}).json()["limits"] == limits
        assert c.post("/api/exit", json={}).status_code == 200
        assert panel.dispatch("video", {})["limits"] == limits


@pytest.mark.parametrize("persona", ["klee", "keqing"])
def test_bundled_sample(panel, monkeypatch, persona):
    with local_http(panel, monkeypatch) as url, httpx.Client(base_url=url, trust_env=False) as c:
        assert c.get("/samples/assistant-D.wav").status_code == 404
        assert c.get("/samples/klee.txt").status_code == 404
        response = c.get(f"/samples/{persona}-D.wav")
        assert response.headers["content-type"].startswith("audio/wav")
        with wave.open(io.BytesIO(response.content)) as audio:
            assert (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) == (1, 2, 24000)
            assert 10 < audio.getnframes() / audio.getframerate() < 20
