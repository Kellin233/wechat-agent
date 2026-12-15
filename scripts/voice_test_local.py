"""Local single-conversation integration runner. No persistent changes to Windows settings."""
import argparse
import os
import re
import secrets
import subprocess
import sys
import threading
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DATA = ROOT / "data" / "voice_test"
URL = "http://127.0.0.1:8787"
STOP = DATA / "stop"
STATUS = DATA / "status"
LOG = DATA / "service.log"


def status(message):
    tmp = STATUS.with_suffix(".tmp")
    tmp.write_text(message, encoding="utf8")
    tmp.replace(STATUS)
    with LOG.open("a", encoding="utf8") as out:
        print(time.strftime("%Y-%m-%d %H:%M:%S"), message, file=out)


def config():
    from wechat_agent.config import AgentConfig, _load_dotenv

    _load_dotenv(ROOT / ".env")
    peer = os.getenv("VOICE_TEST_PEER", "").strip()
    if not re.fullmatch(r"wxid_[a-zA-Z0-9_-]+", peer):
        raise ValueError("Set VOICE_TEST_PEER in .env")
    if not (os.getenv("DEEPSEEK_API_KEY") and os.getenv("DASHSCOPE_API_KEY")):
        raise ValueError("Missing DEEPSEEK_API_KEY or DASHSCOPE_API_KEY")
    token = secrets.token_urlsafe(32)
    os.environ.update(WECHAT_VOICE_TEST_PEER=peer, WECHAT_TARGET=peer,
                      WECHAT_AGENT_TOKEN=token, WECHAT_BRIDGE_URL=URL, AGENT_DATA_DIR=str(DATA),
                      NO_PROXY="127.0.0.1,localhost,api.deepseek.com", WECHAT_FORWARD_ENABLED="0")
    return peer, AgentConfig(
        budget_daily=os.getenv("AGENT_BUDGET_DAILY", "5"),
        budget_monthly=os.getenv("AGENT_BUDGET_MONTHLY", "50"),
        group_budgets=os.getenv("AGENT_GROUP_BUDGETS", "{}"),
        budget_holidays=os.getenv("AGENT_BUDGET_HOLIDAYS", ""),
        data_dir=DATA, personas_dir=ROOT / "personas", skills_dir=ROOT / "skills",
        agent_token=token, admin_user_id="", provider="openai_compat",
        openai_base_url="https://api.deepseek.com/v1", openai_model="deepseek-flash",
        openai_api_key=os.environ["DEEPSEEK_API_KEY"],
        dashscope_api_key=os.environ["DASHSCOPE_API_KEY"],
        voice_id=os.getenv("VOICE_ID") or "longanyang", burst_quiet_s=0.8,
    )


def existing_session():
    from wechatauto import WeChatDB

    class ExistingSession(WeChatDB):
        def _unavailable(self, *args, **kwargs):
            raise RuntimeError("Existing WeChat session unavailable")

        extract_master_key = extract_keys = _all_key_candidates = _collect_key_candidates = _unavailable

    return ExistingSession()


def check_contact(peer):
    db = existing_session()
    title = db.get_nickname(peer)
    matches = [r["username"] for r in db.search_contact(title)
               if (r["remark"] or r["nick_name"]) == title]
    if not title or title == peer or db.wxid == peer or matches != [peer]:
        raise ValueError("Contact missing or ambiguous")
    return db


def serve():
    import win32api
    import win32event
    import winerror
    from wechat_agent.gateway.http_server import make_http_server
    from wechat_agent.core.session import SessionRuntime
    from wechat_agent.core.tools import ToolRegistry
    from wechat_agent.core.voice import register_voice_tools
    from wechat_agent.providers.openai_compat import OpenAICompatProvider
    from wechat_agent.storage.db import Database

    lock = win32event.CreateMutex(None, False, r"Local\WechatAgentVoiceTest")
    if win32api.GetLastError() == winerror.ERROR_ALREADY_EXISTS:
        return
    STOP.unlink(missing_ok=True)
    stage = "configuration"
    try:
        status("starting")
        peer, cfg = config()
        stage = "contact check"
        os.chdir(DATA)
        group = os.environ.get("VOICE_TEST_GROUP", "").strip()
        if group:
            from dataclasses import replace
            wechat = existing_session()
            rooms = [g["username"] for g in wechat.get_groups()
                     if g.get("name") == group and g["username"].endswith("@chatroom")]
            if len(rooms) != 1:
                raise ValueError("Test group unavailable or ambiguous")
            peer = rooms[0]
            os.environ.update(WECHAT_TEST_GROUP=group, WECHAT_VOICE_TEST_PEER=peer, WECHAT_TARGET=peer)
            cfg = replace(cfg, default_persona="klee",
                          group_cooldown_s=0, group_prompt_dedup_window_s=0,
                          output_dedup_window_s=0, data_dir=DATA / "group")
            cfg.data_dir.mkdir(exist_ok=True)
            os.environ["AGENT_DATA_DIR"] = str(cfg.data_dir)
        else:
            wechat = check_contact(peer)
        stage = "adapter initialization"
        from adapters.windows_wechat import adapter

        stage = "local gateway"
        reg = ToolRegistry()
        register_voice_tools(reg)
        if group:
            from wechat_agent.tools.builtin import register_builtin_tools
            from wechat_agent.tools.games import register_game_tools
            available = ToolRegistry()
            register_builtin_tools(available, personas_dir=cfg.personas_dir, default_persona="klee")
            for name in ("help", "daily_fortune", "group_stats"):
                reg.register(available.get(name))
            register_game_tools(reg)
        provider = OpenAICompatProvider(base_url=cfg.openai_base_url, api_key=cfg.openai_api_key,
                                        model=cfg.openai_model)
        db = Database(cfg.db_path)
        runtime = SessionRuntime(config=cfg, db=db, registry=reg, provider=provider)
        if group:
            for previous in runtime.enabled_group_ids():
                if previous != peer:
                    runtime.set_group_enabled(previous, False)
            runtime.set_group_enabled(peer, True, group)
        server = make_http_server(runtime, host="127.0.0.1", port=8787, test_peer=peer)
        # Never deliver a reply left behind by a previous test session.
        with db.transaction() as conn:
            old = conn.execute("SELECT kind,media_file FROM outbound_commands "
                               "WHERE status IN ('pending','inflight')").fetchall()
            conn.execute("UPDATE outbound_commands SET status='failed', last_error='test_restarted' "
                         "WHERE status IN ('pending','inflight')")
        for row in old:
            if row["kind"] == "voice":
                runtime.speech.cleanup(row["media_file"])
        stop = threading.Event()

        def watch():
            while not stop.wait(0.4):
                if STOP.exists():
                    stop.set()

        threading.Thread(target=watch, daemon=True).start()
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            stage = "group listener" if group else "DM listener"
            adapter.main(db=wechat, stop=stop, ready=lambda: status("ready-group" if group else "ready"))
        finally:
            stop.set()
            server.shutdown()
            server.server_close()
            runtime.wait_for_inflight(timeout_s=40)
            provider.close()
            db.close()
        status("stopped")
    except BaseException as exc:
        status(f"failed: {stage} ({type(exc).__name__})")
        raise
    finally:
        lock.Close()


def running():
    import win32event
    import win32api
    import winerror
    handle = win32event.CreateMutex(None, False, r"Local\WechatAgentVoiceTest")
    active = win32api.GetLastError() == winerror.ERROR_ALREADY_EXISTS
    handle.Close()
    return active


def health(group=False):
    try:
        with httpx.Client(timeout=2, trust_env=False) as client:
            info = client.get(URL + "/health").json()
            return (info.get("ok") and info.get("enabledGroups") == int(group)
                    and info.get("provider") == "openai_compat"
                    and client.get(URL + "/wechat/agent/next?wait=0").status_code == 401)
    except (ValueError, httpx.HTTPError):
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("start", "stop", "status", "serve"))
    action = parser.parse_args().action
    DATA.mkdir(parents=True, exist_ok=True)
    os.chdir(ROOT)
    if action == "serve":
        serve()
        return
    if action == "stop":
        if running():
            STOP.touch()
            for _ in range(180):
                if not running():
                    break
                time.sleep(1)
            else:
                raise SystemExit("Still draining. No process was forcibly terminated.")
        print("Voice test stopped.")
        return
    if action == "start" and not running():
        STATUS.unlink(missing_ok=True)
        process = subprocess.Popen(
            [sys.executable, "-X", "utf8", str(Path(__file__).resolve()), "serve"],
            cwd=ROOT, creationflags=subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP,
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        for _ in range(120):
            if process.poll() is not None or (STATUS.exists() and STATUS.read_text("utf8") in ("ready", "ready-group")):
                break
            time.sleep(0.25)
    state = STATUS.read_text("utf8") if STATUS.exists() else "not started"
    if state in ("ready", "ready-group") and running() and health(state == "ready-group"):
        mode = "one group | DMs off" if state == "ready-group" else "one DM | groups off"
        print("Voice test ready | 127.0.0.1:8787 | deepseek-flash | " + mode)
    else:
        raise SystemExit(f"Voice test unavailable ({state}). Check data/voice_test/service.log")


if __name__ == "__main__":
    main()
