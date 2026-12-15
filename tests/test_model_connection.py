from unittest.mock import Mock

import httpx
import pytest

from wechat_agent.providers.codex_responses import CodexResponsesProvider
from wechat_agent.types import LLMResponse
from test_self_nick_suffix_mention import _make_runtime, _event, GROUP_ID


@pytest.fixture
def provider(tmp_path, monkeypatch):
    p = CodexResponsesProvider(auth_path=tmp_path / "unused")
    monkeypatch.setattr(p, "_get_credentials", Mock(return_value=("test", "account")))
    monkeypatch.setattr(p, "_send_sse", Mock())
    yield p
    p.close()


def test_reconnect(provider):
    provider._send_sse.side_effect = [httpx.ConnectError("EOF"), LLMResponse(content="ok")]
    assert provider.chat(instructions="", messages=[]).content == "ok"
    assert provider._send_sse.call_args.args[-1] < 40


@pytest.mark.parametrize("error, calls", [(httpx.ConnectTimeout, 3), (httpx.ReadError, 1)])
def test_bounded(provider, error, calls):
    provider._send_sse.side_effect = error("EOF")
    with pytest.raises(error):
        provider.chat(instructions="", messages=[])
    assert provider._send_sse.call_count == calls


def test_alerts(tmp_path):
    rt, main, _ = _make_runtime(tmp_path)
    main.chat = Mock(side_effect=httpx.ConnectError("private detail"))
    for i in range(4):
        with pytest.raises(httpx.ConnectError):
            rt.handle_event(_event(str(i), f"@合成助手 请回答问题{i}", mentioned=True))
    with rt.db.transaction() as conn:
        rows = conn.execute("select conversation_id,text from outbound_commands").fetchall()
        assert sum(r[0] == GROUP_ID for r in rows) == 4
        assert sum(r[0] == "wxid_admin" for r in rows) == 1
        assert all("private detail" not in r[1] for r in rows)
        assert conn.execute("select count(*) from inbox_tasks where status='failed'").fetchone()[0] == 4


def test_compatible(tmp_path, monkeypatch):
    from wechat_agent.providers.openai_compat import OpenAICompatProvider
    p = OpenAICompatProvider(base_url="https://example.invalid", api_key="", model="test")
    response = httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})
    monkeypatch.setattr(p._client, "post", Mock(side_effect=[httpx.ConnectError("EOF"), response]))
    try:
        assert p.chat(instructions="", messages=[]).content == "ok"
    finally:
        p.close()


def test_planner_failure(tmp_path):
    rt, main, planner = _make_runtime(tmp_path)
    planner.chat = Mock(side_effect=httpx.ConnectError("EOF"))
    rt.handle_event(_event("empty", "@合成助手", mentioned=True))
    with rt.db.transaction() as conn:
        assert conn.execute("select count(*) from outbound_commands").fetchone()[0] == 1


def test_short_deadline(provider):
    provider._send_sse.side_effect = httpx.ConnectError("EOF")
    with pytest.raises(httpx.ConnectError):
        provider.chat(instructions="", messages=[], timeout_s=0.1)
    assert provider._send_sse.call_count == 1


def test_no_ambient_notice_and_reset(tmp_path):
    rt, _, _ = _make_runtime(tmp_path)
    for failed in (True, True, False, True, True):
        rt._record_connection(failed)
    with rt.db.transaction() as conn:
        assert conn.execute("select count(*) from outbound_commands").fetchone()[0] == 0
