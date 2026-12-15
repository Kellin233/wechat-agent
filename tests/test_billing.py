from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from unittest.mock import Mock

import httpx
import pytest

from wechat_agent.billing import BEIJING, Billing, BudgetExceeded, characters, price
from wechat_agent.config import AgentConfig
from wechat_agent.core.session import SessionRuntime
from wechat_agent.core.tools import ToolRegistry
from wechat_agent.providers.openai_compat import OpenAICompatProvider
from wechat_agent.providers.dashscope_voice import DashScopeVoice
from wechat_agent.storage.db import Database
from wechat_agent.types import InboundEvent


@pytest.fixture
def db(tmp_path):
    database = Database(tmp_path / "billing.db")
    yield database
    database.close()


def test_tariffs():
    def rate(day, hour, minute=0):
        return price("deepseek-flash", datetime(2026, 12, day, hour, minute, tzinfo=BEIJING))
    assert rate(15, 9) == rate(15, 17, 59) == (40, 2000, 8000)
    assert rate(15, 12) == rate(15, 18) == rate(13, 10) == (20, 1000, 4000)
    assert price("deepseek-v4-pro", datetime(2026, 10, 1, 10)) == (150, 4500, 13500)
    assert characters("中A文123") == 8


def test_runtime_and_admin(db):
    cfg = AgentConfig(data_dir=db.db_path.parent, admin_user_id="admin")
    client = OpenAICompatProvider(base_url="https://api.deepseek.com", api_key="", model="deepseek-flash")
    response = {"usage": {"prompt_tokens": 100, "prompt_cache_hit_tokens": 30, "completion_tokens": 20},
                "choices": [{"message": {"content": "你好"}}]}
    client._client.post = Mock(return_value=httpx.Response(200, json=response))
    rt = SessionRuntime(config=cfg, db=db, provider=client, registry=ToolRegistry())

    def message(user, text, ident, group=False):
        return rt.handle_event(InboundEvent(ident, "g@chatroom" if group else user, group, user, "用户", text))
    assert message("member", "今天怎么样", "t0").reply_text == "你好"
    with db.read() as conn:
        row = conn.execute("SELECT * FROM api_usage").fetchone()
    assert (row["scope_id"], row["persona"], row["event_id"]) == ("dm:member", "assistant", "t0")
    assert row["nano"] in (301200, 150600)
    assert row["status"] == "reported"
    assert message("member", "/费用", "t1").reason == "admin_dm_only"
    rt.set_group_enabled("g@chatroom", True)
    assert message("admin", "/费用", "t2", True).reason == "admin_dm_only"
    assert "命中 30" in message("admin", "/费用", "t3").reply_text
    assert "dm:member" in message("admin", "/费用 本月 会话", "t4").reply_text
    assert client._client.post.call_count == 1
    client.close()


def test_group_concurrency_and_limits(db):
    cfg = AgentConfig(group_budgets='{"g@chatroom":{"daily":0.001}}')
    notify = Mock()
    billing = Billing(db, cfg, notify)
    def spend(i):
        with billing.scope("group:g@chatroom"):
            try:
                billing.speech("tts", "cosyvoice-v3-flash", 2, lambda: {})
                return True
            except BudgetExceeded:
                return False
    with ThreadPoolExecutor(max_workers=8) as pool:
        assert sum(pool.map(spend, range(15))) == 5
    assert notify.call_count == 2
    with billing.scope("group:other@chatroom"):
        billing.speech("asr", "qwen3-asr-flash", 1, lambda: {"usage": {"duration": 2}})
    report = billing.command("/费用 今天")
    assert "0.001440" in report and "转写 2 秒" in report
    assert "估算含预留 ¥0.001000" in report


def test_monthly_rollover(db):
    billing = Billing(db, AgentConfig(budget_monthly="0.01"))
    def spend(month, day):
        now = datetime(2026, month, day, 12, tzinfo=BEIJING)
        ticket = billing.reserve("chat", "deepseek-flash", 10000000, now)
        billing.settle(ticket, 10000000, "estimated")
    spend(11, 1)
    with pytest.raises(BudgetExceeded):
        spend(11, 2)
    spend(12, 1)


def test_voice_rejected_retry(db):
    def handle(request):
        if b"instruction" in request.content:
            return httpx.Response(400, json={"code": "InvalidParameter"})
        return httpx.Response(200, json={"usage": {"characters": 4}, "output": {"audio": {"url": ""}}})
    with httpx.Client(transport=httpx.MockTransport(handle)) as client:
        tts = DashScopeVoice(client, "dummy")
        tts.billing = Billing(db, AgentConfig())
        with pytest.raises(RuntimeError, match="audio location"):
            tts.synthesize("你好", instruction="test")
    with db.read() as conn:
        assert [tuple(r) for r in conn.execute("SELECT status,nano FROM api_usage ORDER BY id")] == [
            ("rejected", 0), ("reported", 400000)]


def test_no_calls_after_exhaustion(db):
    client = OpenAICompatProvider(base_url="https://api.deepseek.com", api_key="", model="deepseek-flash")
    client._client.post = Mock()
    rt = SessionRuntime(config=AgentConfig(budget_daily="0"), db=db, provider=client, registry=ToolRegistry())
    result = rt.handle_event(InboundEvent("id", "u", False, "u", "用户", "你好"))
    assert result.reason == "budget_exceeded"
    client._client.post.assert_not_called()
    client.close()


def test_partial_usage_and_uncertain_requests(db):
    billing = Billing(db, AgentConfig())
    def send():
        return {"usage": {"prompt_tokens": 90, "completion_tokens": 10}}
    billing.chat({"model": "deepseek-flash"}, "planner:group:demo", send)
    billing.chat({"model": "other"}, "vision:dm:test", send)
    with pytest.raises(TimeoutError):
        billing.speech("tts", "cosyvoice-v3-flash", 5, Mock(side_effect=TimeoutError))
    with db.read() as conn:
        rows = conn.execute("SELECT * FROM api_usage ORDER BY id").fetchall()
    assert rows[0]["scope_id"] == "group:demo" and rows[0]["status"] == "estimated"
    assert rows[1]["scope_id"] == "dm:test" and rows[1]["status"] == "unpriced"
    assert rows[2]["status"] == "uncertain" and rows[2]["nano"] == 500000


def test_asr_measures_wav_when_duration_not_returned(db):
    import io
    import wave
    buf = io.BytesIO()
    with wave.open(buf, "wb") as stream:
        stream.setparams((1, 2, 16000, 0, "NONE", ""))
        stream.writeframes(bytes(48000))
    with httpx.Client() as client:
        provider = DashScopeVoice(client, "dummy")
        provider.billing = Billing(db, AgentConfig())
        provider._request = Mock(return_value={"choices": [{"message": {"content": "测试"}}]})
        assert provider.transcribe(buf.getvalue()) == "测试"
    assert "0.000330" in provider.billing.command("/费用 今天")
