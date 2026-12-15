"""Local WeChat Agent control panel. Only a deliberate Start creates a listener."""
import base64
import json
import os
import re
import secrets
import subprocess
import sys
import threading
import time
import uuid
import webbrowser
from contextlib import closing
from dataclasses import replace
from datetime import datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from wechat_agent.billing import BEIJING, Billing, BudgetExceeded, YUAN
from wechat_agent.config import AgentConfig
from wechat_agent.core.session import SessionRuntime
from wechat_agent.core.tools import ToolRegistry
from wechat_agent.core.voice import register_voice_tools, save
from wechat_agent.core.voice_profile import binding_path, bind_voice, load_profile
from wechat_agent.memory.context import parse_persona_frontmatter
from wechat_agent.gateway.http_server import make_http_server
from wechat_agent.providers.dashscope_voice import DashScopeVoice, VoiceError
from wechat_agent.providers.openai_compat import OpenAICompatProvider
from wechat_agent.providers.tls import client_verify
from wechat_agent.storage.db import Database
from wechat_agent.tools.builtin import register_builtin_tools
from wechat_agent.tools.games import register_game_tools
from wechat_agent.types import InboundEvent

DATA = ROOT / "data" / "console"
STATIC = ROOT / "scripts" / "console"
URL = "http://127.0.0.1:8790"
MODELS = ("deepseek-flash", "deepseek-v4-pro")
VOICES = ("longhuhu_v3", "longanhuan", "longanyang")


def write_file(path, data):
    tmp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    tmp.write_text(data, "utf8")
    tmp.replace(path)


def persona_source(cfg, key):
    if not re.fullmatch(r"[\w-]+", key):
        raise ValueError("无效的人设")
    path = cfg.personas_dir / (key + ".md")
    if path.is_symlink() or path.resolve().parent != cfg.personas_dir.resolve():
        raise ValueError("无效的人设路径")
    raw = path.read_text("utf8")
    meta, prompt = parse_persona_frontmatter(raw)
    return path, raw, dict(name=str(meta.get("name") or key), prompt=prompt)


def voice_library():
    path = DATA / "voices.json"
    return json.loads(path.read_text("utf8")) if path.is_file() else {}


def remember_voice(voice, name):
    if not re.fullmatch(r"[\w-]+", voice) or not 1 <= len(name.strip()) <= 60:
        raise ValueError("请填写有效的音色名称和 ID")
    library = voice_library()
    library[voice] = name.strip()
    write_file(DATA / "voices.json", json.dumps(library, ensure_ascii=False))


def options():
    base = AgentConfig.from_env(ROOT / ".env")
    cfg = replace(base, data_dir=DATA, personas_dir=ROOT / base.personas_dir,
                  skills_dir=ROOT / base.skills_dir, provider="openai_compat",
                  openai_base_url="https://api.deepseek.com/v1", openai_model="deepseek-flash",
                  openai_api_key=os.getenv("DEEPSEEK_API_KEY", ""), agent_token=secrets.token_urlsafe(32))
    profiles = {}
    for path in sorted(cfg.personas_dir.glob("*.md")):
        if re.fullmatch(r"[\w-]+", path.stem):
            profile = load_profile(cfg, path.stem)
            profiles[path.stem] = dict(voice_id=profile.fallback or profile.voice
                                       if binding_path(cfg, path.stem).exists() else profile.voice,
                                       voice_rate=profile.rate, voice_role=profile.role)
    settings = dict(peers=[], profiles=profiles, daily=cfg.budget_daily, monthly=cfg.budget_monthly,
                    model=cfg.openai_model, dm=15, group=5, account="", autostart=False, autoReply=False)
    path = DATA / "settings.json"
    if path.exists():
        stored = json.loads(path.read_text("utf8"))
        profiles.update(stored.pop("profiles", {}))
        settings.update(stored)
    if "klee" in profiles and "keqing" in profiles:
        cfg = replace(cfg, default_persona="klee")
        if not any(peer.get("persona") == "assistant" for peer in settings["peers"]):
            profiles.pop("assistant", None)
        settings["profiles"] = {"klee": profiles["klee"], "keqing": profiles["keqing"], **profiles}
    return cfg, settings


def configured(base, settings):
    groups = json.loads(base.group_budgets)
    seen = set()
    for peer in settings["peers"]:
        cid = peer["id"]
        if (not re.fullmatch(r"(?:wxid_[\w-]+|[\w-]+@chatroom)", cid)
                or cid in seen or peer["persona"] not in settings["profiles"] or not peer["name"].strip()
                or any(type(peer[k]) is not bool for k in ("enabled", "all", "voice", "asr"))):
            raise ValueError("请检查会话")
        seen.add(cid)
        if cid.endswith("@chatroom"):
            limits = {k: peer[k] for k in ("daily", "monthly") if peer.get(k, "") != ""}
            if limits:
                groups[cid] = limits
    if settings["model"] not in MODELS or any(type(settings[k]) is not int or not 0 <= settings[k] <= 100
                                               for k in ("dm", "group")):
        raise ValueError("请检查模型和语音概率")
    for name, profile in settings["profiles"].items():
        binding_path(base, name)
        if (not (base.personas_dir / (name + ".md")).is_file()
                or not re.fullmatch(r"[\w-]+", profile["voice_id"])
                or not .5 <= float(profile["voice_rate"]) <= 2):
            raise ValueError("请检查音色与语速")
    cfg = replace(base, openai_model=settings["model"], budget_daily=str(settings["daily"]),
                  budget_monthly=str(settings["monthly"]), group_budgets=json.dumps(groups),
                  voice_profiles=settings["profiles"], voice_chances=(settings["dm"], settings["group"]))
    Billing(None, cfg)
    return cfg


def runtime(cfg, db):
    available, reg = ToolRegistry(), ToolRegistry()
    register_builtin_tools(available, personas_dir=cfg.personas_dir, default_persona=cfg.default_persona)
    for name in ("help", "daily_fortune", "group_stats"):
        reg.register(available.get(name))
    register_game_tools(reg)
    register_voice_tools(reg)
    provider = OpenAICompatProvider(base_url=cfg.openai_base_url, api_key=cfg.openai_api_key,
                                    model=cfg.openai_model)
    return SessionRuntime(config=cfg, db=db, registry=reg, provider=provider)


def lookup(wx, query):
    found = {}
    for row in wx.search_contact(query):
        cid = row["username"]
        title = row["remark"] or row["nick_name"]
        if title and cid.startswith("wxid_") and cid != wx.wxid and not cid.endswith("@chatroom"):
            found[cid] = title
    for row in wx.get_groups():
        cid, name = row["username"], row.get("name") or ""
        if name and (query in name or query == cid):
            found[cid] = name
    return found


def verified(wx, settings):
    if not wx.wxid or wx.wxid != settings["account"]:
        raise ValueError("当前账号已变化，请重新选择会话")
    peers = {}
    for row in settings["peers"]:
        if not row["enabled"]:
            continue
        matches = [cid for cid, name in lookup(wx, row["name"]).items() if name == row["name"]]
        if matches != [row["id"]]:
            raise ValueError("存在重名或失效会话，请重新选择")
        peers[row["id"]] = dict(row, account=wx.wxid)
    if not peers:
        raise ValueError("请至少开启一个会话")
    return peers


def watch_controller(stop):
    import msvcrt
    import win32pipe
    # A pending synchronous read on this pipe can block Windows DLL imports
    # (including NumPy in the UIA driver). Only check whether the parent closed it.
    try:
        handle = msvcrt.get_osfhandle(sys.stdin.fileno())
        while not stop.is_set():
            win32pipe.PeekNamedPipe(handle, 0)
            stop.wait(0.1)
    except (OSError, win32pipe.error):
        stop.set()


class Progress:
    """Only lifecycle timings and opaque command IDs. No chat text."""
    def __init__(self):
        self.lock = threading.Lock()
        self.events = {}
        self.delivery = {}
        self.desktop = "连接中"
        self.recoveries = 0

    def save(self):
        try:
            write_file(DATA / "progress", json.dumps(dict(desktop=self.desktop, recoveries=self.recoveries,
                                                         delivery=self.delivery, events=list(self.events.values()))))
        except OSError:
            pass  # A busy status file must never interrupt delivery.

    def report(self, desktop, recoveries, command_id=None):
        with self.lock:
            self.desktop, self.recoveries = desktop, recoveries
            if command_id and desktop != "已连接":
                self.delivery.setdefault(command_id, []).append([desktop, time.time()])
                while len(self.delivery) > 40:
                    self.delivery.pop(next(iter(self.delivery)))
            self.save()

    def update(self, eid, stage, commands=()):
        with self.lock:
            now = time.time()
            event = self.events.setdefault(eid, dict(start=now, steps=[], ids=[]))
            event["steps"].append([stage, now])
            event["ids"] = list(commands)
            while len(self.events) > 20:
                self.events.pop(next(iter(self.events)))
            self.save()


def worker():
    from scripts.voice_test_local import existing_session
    status = DATA / "status"
    stop = threading.Event()

    threading.Thread(target=watch_controller, args=(stop,), daemon=True).start()
    base, settings = options()
    cfg = replace(configured(base, settings), managed_console=True)
    progress = Progress()
    progress.save()
    os.chdir(DATA)
    stage = "无法连接已登录的微信"
    try:
        wx = existing_session()
        stage = "账号或会话校验失败，请检查重名、改名和登录账号"
        peers = verified(wx, settings)
        if stop.is_set():
            return
        first = next(iter(peers))
        os.environ.update(WECHAT_VOICE_TEST_PEER=first, WECHAT_TARGET=first, WECHAT_TEST_START_SEQ="0",
                          WECHAT_TEST_GROUP=peers[first]["name"] if first.endswith("@chatroom") else "",
                          WECHAT_AGENT_TOKEN=cfg.agent_token, WECHAT_BRIDGE_URL="http://127.0.0.1:8787",
                          AGENT_DATA_DIR=str(DATA), WECHAT_FORWARD_ENABLED="0", NO_PROXY="127.0.0.1,localhost")
        stage = "微信适配器或本地端口已被占用"
        from adapters.windows_wechat import adapter
        with closing(Database(cfg.db_path)) as db:
            rt = runtime(cfg, db)
            rt.progress = progress.update
            rt.sender_account = wx.wxid
            rt.sender_nickname = wx.get_self_info().get("nick_name") or ""
            with db.transaction() as conn:
                conn.execute("UPDATE scopes SET enabled=0")
                old = conn.execute("SELECT media_file FROM outbound_commands WHERE kind='voice' "
                                   "AND status IN ('pending','inflight')").fetchall()
                conn.execute("UPDATE outbound_commands SET status='failed',last_error='stale' "
                             "WHERE status IN ('pending','inflight')")
                for cid, p in peers.items():
                    scope, _, _ = rt.get_or_create_scope(conversation_id=cid, is_group=cid.endswith("@chatroom"),
                                                        display_name=p["name"])
                    conn.execute("UPDATE scopes SET enabled=1,persona=? WHERE scope_id=?", (p["persona"], scope.scope_id))
                    for feature, key in (("output", "voice"), ("input", "asr")):
                        save(db, f"voice:{scope.scope_id}:{feature}", p[key])
            for row in old:
                rt.speech.cleanup(row[0])
            server = make_http_server(rt, host="127.0.0.1", port=8787, allowed_peers=frozenset(peers))
            threading.Thread(target=server.serve_forever, daemon=True).start()
            try:
                stage = "监听异常退出，请检查微信状态"
                if not stop.is_set():
                    try:
                        adapter.main(db=wx, stop=stop, managed=peers, report=progress.report,
                                     ready=lambda: write_file(status, "running"))
                    except TimeoutError:
                        stage = "微信桌面控制未就绪，请打开并解锁微信主窗口后再启动"
                        raise
            finally:
                server.shutdown()
                server.server_close()
                rt.wait_for_inflight(timeout_s=45)
                rt.provider.close()
    except BaseException:
        write_file(status, stage)
        raise


def startup(enabled):
    import winreg
    with winreg.CreateKey(winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Windows\CurrentVersion\Run") as key:
        if enabled:
            command = subprocess.list2cmdline([str(Path(sys.executable).with_name("pythonw.exe")),
                                               "-X", "utf8", str(Path(__file__).resolve()), "--login"])
            winreg.SetValueEx(key, "LocalWeChatAgent", 0, winreg.REG_SZ, command)
        else:
            try:
                winreg.DeleteValue(key, "LocalWeChatAgent")
            except FileNotFoundError:
                pass


class Panel:
    def __init__(self):
        DATA.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.process = None
        self.state = "stopped"
        self.error = ""
        self.base, self.settings = options()
        self.cfg = configured(self.base, self.settings)
        self.db = Database(self.cfg.db_path)
        self.cable = "未检测"
        self.choices = {}
        self.account = self.settings["account"]

    def refresh(self):
        if self.process is not None:
            status = DATA / "status"
            value = status.read_text("utf8") if status.exists() else ""
            if self.process.poll() is not None:
                if self.state not in ("pausing", "stopping"):
                    self.error = value if value and value != "running" else "监听进程已退出"
                self.state = "paused" if self.state == "pausing" else "stopped"
                self.process.stdin.close()
                self.process = None
            elif value == "running" and self.state == "starting":
                self.state = "running"
            elif self.state == "starting" and (value or time.monotonic() - self.started_at >= 30):
                self.error = value or "连接微信超时，请检查微信主窗口和登录状态后重试"
                self.state = "stopping"
                self.process.stdin.close()

    def control(self, action):
        self.refresh()
        if action == "start":
            if self.process:
                raise ValueError("服务正在运行或退出")
            if not self.cfg.openai_api_key:
                raise ValueError("请先在 .env 配置 DEEPSEEK_API_KEY")
            if not self.settings["account"] or not any(p["enabled"] for p in self.settings["peers"]):
                raise ValueError("请先在会话页面添加并启用会话")
            (DATA / "status").unlink(missing_ok=True)
            self.process = subprocess.Popen(
                [sys.executable, "-X", "utf8", str(Path(__file__).resolve()), "--worker"],
                cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            self.state, self.error = "starting", ""
            self.started_at = time.monotonic()
        elif self.process:
            self.state = "pausing" if action == "pause" else "stopping"
            self.process.stdin.close()
        else:
            self.state = "stopped"

    def persist(self, settings):
        cfg = configured(self.base, settings)
        if settings["autoReply"] and not settings["autostart"]:
            raise ValueError("先开启管理服务自启动")
        if settings["autostart"] != self.settings["autostart"]:
            startup(settings["autostart"])
        write_file(DATA / "settings.json", json.dumps(settings, ensure_ascii=False, indent=2))
        self.settings, self.cfg = settings, cfg

    def message_log(self, conn, before=None, conversation=""):
        # Tie-break even and odd keys keep two tables stable across page refreshes.
        stamp, seq = before or (10**12, 2**63-1)
        scope = ("group:" if conversation.endswith("@chatroom") else "dm:") + conversation
        rows = conn.execute("""
            WITH incoming AS (
                SELECT m.created_at, m.id*2 AS seq, 'in' AS direction,
                       substr(m.scope_id,instr(m.scope_id,':')+1) AS conversation_id,
                       m.sender_id,m.sender_name,'' AS persona,
                       CASE WHEN m.msg_type IN ('voice','语音') OR i.raw_msg_type IN ('voice','语音')
                            THEN 'voice' ELSE m.msg_type END AS kind,
                       m.content AS text,'received' AS status,'' AS last_error
                FROM normalized_messages m LEFT JOIN inbound_events i ON i.event_id=m.event_id
                WHERE m.is_bot=0 AND (:all_peers OR m.scope_id=:scope)
                  AND m.created_at<=:stamp AND (m.created_at,m.id*2)<(:stamp,:seq)
                  AND NOT EXISTS (SELECT 1 FROM forgotten_sources f WHERE f.scope_id=m.scope_id
                                  AND f.source_event_id=m.event_id)
                ORDER BY m.created_at DESC,m.id DESC LIMIT 21
            ), outgoing AS (
                SELECT o.created_at,o.rowid*2+1 AS seq,'out' AS direction,o.conversation_id,
                       COALESCE(s.account_id,m.account_id,'') AS sender_id,
                       COALESCE(s.nickname,m.sender_name,'') AS sender_name,
                       COALESCE(s.persona,'') AS persona,o.kind,o.text,o.status,o.last_error
                FROM outbound_commands o LEFT JOIN outbound_senders s ON s.command_id=o.command_id
                LEFT JOIN normalized_messages m ON m.is_bot=1 AND m.outbound_command_id=o.command_id
                WHERE (:all_peers OR o.conversation_id=:peer)
                  AND o.created_at<=:stamp AND (o.created_at,o.rowid*2+1)<(:stamp,:seq)
                ORDER BY o.created_at DESC,o.rowid DESC LIMIT 21
            )
            SELECT * FROM incoming UNION ALL SELECT * FROM outgoing
            ORDER BY created_at DESC,seq DESC LIMIT 21
        """, dict(stamp=float(stamp), seq=int(seq), all_peers=not conversation, scope=scope, peer=conversation))
        return [dict(row) for row in rows]

    def summary(self, records=False, before=None, conversation=""):
        today = datetime.now(BEIJING).date()
        day = today.isoformat()
        start = min(today.replace(day=1), today - timedelta(days=6)).isoformat()
        activity = {}
        if self.state == "running":
            try:
                activity = json.loads((DATA / "progress").read_text("utf8"))
            except (OSError, ValueError):
                pass
        with self.db.read() as c:
            activity["queued"] = c.execute("SELECT count(*) FROM outbound_commands WHERE status='pending'").fetchone()[0]
            elapsed = []
            delivery = activity.pop("delivery", {})
            for event in activity.get("events", []):
                ids = event.pop("ids")
                if not ids:
                    continue
                placeholders = ",".join("?" for _ in ids)
                rows = c.execute("SELECT status,updated_at FROM outbound_commands "
                                 f"WHERE command_id IN ({placeholders})", ids).fetchall()
                states = {row[0] for row in rows}
                stages = [step for cid in ids for step in delivery.get(cid, [])]
                event["steps"].extend(stages)
                if "inflight" in states and not stages:
                    event["steps"].append([activity["desktop"] if activity["desktop"] != "已连接" else "正在发送", time.time()])
                elif rows and not states.intersection({"inflight", "pending"}):
                    end = max(row[1] for row in rows)
                    event["steps"].append(["发送成功" if states == {"sent"} else "发送异常", end])
                    if states == {"sent"}:
                        elapsed.append(end - event["start"])
            activity["average"] = sum(elapsed)/len(elapsed) if elapsed else None
            usage = c.execute("SELECT day,kind,sum(nano),count(*) FROM api_usage WHERE day BETWEEN ? AND ? "
                              "GROUP BY day,kind", (start, day)).fetchall()
            since = datetime.now(BEIJING).replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
            sent = dict(c.execute("SELECT kind,count(*) FROM outbound_commands WHERE status='sent' "
                                  "AND created_at>=? GROUP BY kind", (since,)))
            recent = self.message_log(c, before, conversation) if records else []
        daily, breakdown, counts = {}, {}, {}
        for date, kind, nano, calls in usage:
            daily[date] = daily.get(date, 0) + nano/YUAN
            counts[date] = counts.get(date, 0) + calls
            if date.startswith(day[:7]):
                breakdown[kind] = breakdown.get(kind, 0) + nano/YUAN
        reasons = {"managed_expired": "超过发送时限", "managed_target_unavailable": "未能确认微信会话",
                   "managed_recording_unresolved": "录音未确认关闭，已暂停发送",
                   "managed_paused": "桌面发送已暂停",
                   "voice_delivery_uncertain": "语音已点击发送，结果待确认，未重发",
                   "managed_voice_before_submit": "录音未完成，改发文字",
                   "managed_text_unverified": "文字发送未确认，未重发",
                   "managed_target_changed": "账号或会话已变化",
                   "voice_synthesis_failed": "语音合成失败，改发文字",
                   "stale": "上次运行遗留，未重发"}
        for item in recent:
            code = item.pop("last_error")
            item["reason"] = reasons.get(code, "微信语音操作失败" if code.startswith("managed_voice_") else "")
            if item["status"] == "inflight" and time.time() - item["created_at"] > 30:
                item["reason"] = "等待微信确认超过 30 秒"
        return dict(state=self.state, error=self.error, activity=activity, cable=self.cable, recent=recent[:20],
                    more=len(recent)>20, sent=sent, daily=daily, counts=counts, breakdown=breakdown,
                    calls=sum(v for d,v in counts.items() if d.startswith(day[:7])), day=day,
                    month=sum(breakdown.values()), llm=bool(self.cfg.openai_api_key),
                    tts=bool(self.cfg.dashscope_api_key))

    def audio(self, args):
        persona = args["persona"]
        if persona not in self.settings["profiles"]:
            raise ValueError("未知人设")
        from scripts.voice_preview import LINES
        label, text = LINES[args["emotion"]]
        profile = load_profile(self.cfg, persona)
        with httpx.Client(timeout=40, trust_env=False, verify=client_verify(trust_env=False)) as client:
            service = DashScopeVoice(client, self.cfg.dashscope_api_key)
            service.billing = Billing(self.db, self.cfg)
            with service.billing.scope("preview", persona, uuid.uuid4().hex):
                try:
                    wav = profile.render(service, text, args["emotion"])
                except VoiceError as exc:
                    if profile.locked:
                        raise ValueError("复刻音色试听失败，请检查音色绑定和百炼服务。未切换到系统音色。") from exc
                    raise
            return dict(wav=base64.b64encode(wav).decode(), text=text, voice=service.used_voice,
                        dropped=service.style_dropped)

    def simulate(self, args):
        persona = args["persona"]
        text = args["text"].strip()
        if not text or len(text) > 1000 or persona not in self.settings["profiles"]:
            raise ValueError("请输入 1 至 1000 字")
        if not self.cfg.openai_api_key:
            raise ValueError("请先配置 DeepSeek")
        from tempfile import TemporaryDirectory
        with TemporaryDirectory(dir=DATA) as tmp:
            cfg = replace(self.cfg, data_dir=Path(tmp), default_persona=persona, admin_user_id="",
                          voice_chances=None, burst_quiet_s=0)
            with closing(Database(cfg.db_path)) as db:
                rt = runtime(cfg, db)
                rt.billing.db = self.db
                rt.billing.notify = None
                rt.billing.default = persona
                eid = uuid.uuid4().hex
                try:
                    result = rt.handle_event(InboundEvent(eid, "simulation", False, "simulation", "体验者", text))
                    packets = [rt.poll_next_outbound(0) for _ in result.outbound_ids]
                    wav = ""
                    for packet in packets:
                        if packet and packet["kind"] == "voice":
                            path = cfg.media_dir / json.loads(packet["mediaFile"])[0]
                            wav = base64.b64encode(path.read_bytes()).decode()
                    with self.db.read() as c:
                        cost = c.execute("SELECT coalesce(sum(nano),0) FROM api_usage WHERE event_id=?", (eid,)).fetchone()[0]
                    return dict(text=result.reply_text or result.reason or "本轮未回复", wav=wav, cost=cost/YUAN,
                                items=[dict(kind=p["kind"], text=p["text"]) for p in packets if p],
                                voice=load_profile(cfg, persona).voice if wav else "")
                finally:
                    rt.provider.close()

    def dispatch(self, action, args):
        if action == "preview":
            return self.audio(args)
        if action == "simulate":
            return self.simulate(args)
        with self.lock:
            self.refresh()
            if action == "state":
                return self.summary(args.get("records") is True, args.get("before"), args.get("conversation", ""))
            if action == "load":
                clones = {}
                for name in self.settings["profiles"]:
                    path = binding_path(self.cfg, name)
                    if path.is_file():
                        clones[name] = path.read_text("utf8").strip()
                people = {k: persona_source(self.cfg, k)[2] for k in self.settings["profiles"]}
                return dict(settings=self.settings, clones=clones, people=people, library=voice_library(),
                            summary=self.summary())
            if action in ("start", "pause", "stop"):
                self.control(action)
                return self.summary()
            if action == "report":
                return {"text": Billing(self.db, self.cfg).command("/费用 " + args["query"])}
            if action == "history":
                with self.db.read() as c:
                    rows = c.execute("SELECT created_at,messages_json FROM turns WHERE scope_id=? "
                                     "ORDER BY id DESC LIMIT 30", (args["scope"],)).fetchall()
                return {"items": [{"time": r[0], "text": m["content"], "role": m["role"]}
                                  for r in reversed(rows) for m in json.loads(r[1])
                                  if m.get("role") in ("user", "assistant") and isinstance(m.get("content"), str)
                                  and m["content"]]}
            if action == "devices":
                import sounddevice as sd
                devs = [d for d in sd.query_devices() if "CABLE" in d["name"].upper()]
                self.cable = "已检测到虚拟线缆" if (any(d["max_input_channels"] for d in devs)
                                            and any(d["max_output_channels"] for d in devs)) else "未找到完整线缆"
                return self.summary()
            if self.process:
                raise ValueError("请先暂停自动回复，再修改配置")
            if action == "persona":
                key = args.get("persona", "")
                prompt = args["prompt"].strip()
                if not 1 <= len(prompt) <= 30000:
                    raise ValueError("提示词长度需为 1 至 30000 字")
                if key:
                    if key not in self.settings["profiles"]:
                        raise ValueError("未知人设")
                    path, raw, current = persona_source(self.cfg, key)
                    if current["prompt"] != args.get("original"):
                        raise ValueError("提示词已变化，请重新加载后再编辑")
                    head = re.match(r"\A\ufeff?---[^\n]*\n.*?^---[ \t]*(?:\n|$)", raw, re.M | re.S)
                    prefix = head.group().rstrip("\n") if head else "---\n---"
                    write_file(path, prefix + "\n" + prompt + "\n")
                else:
                    name = args["name"].strip()
                    if not re.fullmatch(r"[\w ·-]{1,32}", name) or name in [
                            persona_source(self.cfg, k)[2]["name"] for k in self.settings["profiles"]]:
                        raise ValueError("请使用未占用的人设名称，支持中英文、数字和空格，最长 32 字")
                    key = "custom_" + uuid.uuid4().hex[:12]
                    path = self.cfg.personas_dir / (key + ".md")
                    write_file(path, f"---\nname: {name}\nvoice_id: longanhuan\nvoice_rate: 1.0\n---\n{prompt}\n")
                    self.base, self.settings = options()
                    self.cfg = configured(self.base, self.settings)
                return {"persona": key}
            if action == "reload":
                self.base, self.settings = options()
                self.cfg = configured(self.base, self.settings)
                return {}
            if action == "search":
                from scripts.voice_test_local import existing_session
                query = args["query"].strip()
                if not query or len(query) > 80:
                    raise ValueError("请输入好友备注、昵称或群名")
                wx = existing_session()
                if self.settings["peers"] and self.settings["account"] != wx.wxid:
                    raise ValueError("当前账号与已保存的会话不一致")
                if wx.wxid != self.account:
                    self.choices.clear()
                matches = lookup(wx, query)
                self.choices.update(matches)
                self.account = wx.wxid
                return dict(items=matches, account=wx.wxid)
            if action == "save":
                settings = args["settings"]
                known = {p["id"]: p["name"] for p in self.settings["peers"]}
                for p in settings["peers"]:
                    if known.get(p["id"]) != p["name"] and self.choices.get(p["id"]) != p["name"]:
                        raise ValueError("请重新搜索并选择会话")
                settings["account"] = (self.settings["account"] or self.account) if settings["peers"] else ""
                self.persist(settings)
                self.choices.clear()
                return {}
            if action == "reset":
                binding_path(self.cfg, args["persona"]).unlink(missing_ok=True)
                return {}
            if action in ("enroll", "bind", "register"):
                if args["persona"] not in self.settings["profiles"]:
                    raise ValueError("未知人设")
                with httpx.Client(timeout=60, trust_env=False, verify=client_verify(trust_env=False)) as client:
                    service = DashScopeVoice(client, self.cfg.dashscope_api_key)
                    if action == "enroll":
                        if args.get("authorized") is not True:
                            raise ValueError("请确认样本授权")
                        label = args.get("name", "").strip()
                        if not 1 <= len(label) <= 60:
                            raise ValueError("请填写音色名称")
                        voice = service.enroll(base64.b64decode(args["sample"], validate=True))
                        remember_voice(voice, label)
                        return {"id": voice}
                    voice = args["id"]
                    if service.voice_status(voice) != "OK":
                        raise ValueError("音色尚未就绪，请稍后再试")
                    if action == "register":
                        remember_voice(voice, args.get("name", ""))
                        return {}
                    bind_voice(self.cfg, args["persona"], voice)
                    return {}
            raise ValueError("未知操作")


def make_server(panel, secret, port=8790):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, data, status=200, mime="application/json"):
            if not isinstance(data, bytes):
                data = json.dumps(data, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", mime + "; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Content-Security-Policy", "default-src 'self'; media-src data: blob:; "
                             "style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'; object-src 'none'")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def local(self):
            return self.headers.get("Host") == f"127.0.0.1:{self.server.server_port}"

        def do_GET(self):
            assets = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"),
                      "/style.css": ("style.css", "text/css")}
            if not self.local() or self.path not in assets:
                return self.reply({}, 404)
            path, mime = assets[self.path]
            self.reply((STATIC / path).read_bytes(), mime=mime)

        def do_POST(self):
            if (not self.local() or self.headers.get("Origin", URL) != URL
                    or not secrets.compare_digest(self.headers.get("Authorization", ""), "Bearer " + secret)):
                return self.reply({"error": "请双击管理面板启动文件重新登录"}, 403)
            try:
                length = int(self.headers.get("Content-Length", 0))
                if not 0 < length <= 14_000_000 or not self.path.startswith("/api/"):
                    return self.reply({}, 400)
                args = json.loads(self.rfile.read(length))
                action = self.path[5:]
                if action == "exit":
                    with panel.lock:
                        panel.control("stop")
                    threading.Thread(target=self.server.shutdown, daemon=True).start()
                    return self.reply({})
                self.reply(panel.dispatch(action, args))
            except BudgetExceeded:
                self.reply({"error": "预算不足，本次请求已拦截"}, 409)
            except ValueError as exc:
                msg = str(exc)
                self.reply({"error": msg if re.match("[一-龥]", msg) else "请检查输入格式和金额"}, 400)
            except Exception as exc:
                self.reply({"error": f"操作未完成（{type(exc).__name__}），请检查服务配置和微信登录状态"}, 400)

    class ConsoleServer(ThreadingHTTPServer):
        # On Windows SO_REUSEADDR lets a second live server bind the same
        # port and replace the first console's access token.
        allow_reuse_address = os.name != "nt"

    return ConsoleServer(("127.0.0.1", port), Handler)


def main():
    os.chdir(ROOT)
    if "--worker" in sys.argv:
        worker()
        return
    panel = Panel()
    token_file = DATA / "access"
    key = secrets.token_urlsafe(32)
    try:
        server = make_server(panel, key)
    except OSError:
        panel.db.close()
        if not token_file.exists():
            raise
        # Only open an existing instance if its static entry point matches.
        with httpx.Client(trust_env=False, timeout=2, verify=client_verify(trust_env=False)) as client:
            if client.get(URL).content != (STATIC / "index.html").read_bytes():
                raise
        webbrowser.open(URL + "/#" + token_file.read_text("utf8"))
        return
    write_file(token_file, key)
    try:
        if "--login" in sys.argv:
            if panel.settings["autostart"] and panel.settings["autoReply"]:
                try:
                    panel.control("start")
                except ValueError as exc:
                    panel.error = str(exc)
        elif "--no-open" not in sys.argv:
            webbrowser.open(URL + "/#" + key)
        server.serve_forever()
    finally:
        panel.control("stop")
        server.server_close()
        panel.db.close()
        token_file.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
