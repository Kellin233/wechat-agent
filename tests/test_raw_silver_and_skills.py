"""Tests for Raw -> Silver pipeline, svrid quote isolation, backfill safety, folding, Single-Flight, and Skills."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any, Sequence

from wechat_agent.config import AgentConfig
from wechat_agent.core.preprocess import fold_ambient_messages_for_view, parse_wechat_appmsg_xml
from wechat_agent.core.session import SessionRuntime
from wechat_agent.core.tools import ToolRegistry
from wechat_agent.storage.db import Database
from wechat_agent.tools.all import register_all_tools
from wechat_agent.types import InboundEvent, LLMResponse, MediaAttachment, ToolCall


class _ScriptedProvider:
    def __init__(self, responses: Sequence[LLMResponse] | None = None) -> None:
        self._responses = list(responses or [])
        self.calls: list[dict[str, Any]] = []

    def chat(
        self,
        *,
        instructions: str,
        messages: Sequence[dict[str, Any]],
        tools: Sequence[dict[str, Any]] = (),
        timeout_s: float = 40.0,
        session_key: str = "",
    ) -> LLMResponse:
        self.calls.append({"instructions": instructions, "messages": list(messages), "tools": list(tools)})
        if self._responses:
            return self._responses.pop(0)
        return LLMResponse(content=f"回复#{len(self.calls)}")


def _make_rt(tmp_path: Path, responses: Sequence[LLMResponse] | None = None) -> tuple[SessionRuntime, _ScriptedProvider]:
    pdir = tmp_path / "personas"
    pdir.mkdir()
    (pdir / "assistant.md").write_text("---\nname: 助手\naliases: [助手]\n---\n你是测试助手。", encoding="utf-8")

    sdir = tmp_path / "skills"
    sdir.mkdir()
    (sdir / "group_insights.md").write_text(
        "---\nname: group_insights\ndescription: 群聊总结与画像SOP\ntriggers: [总结, 画像]\n---\n先调 search_history。",
        encoding="utf-8",
    )

    cfg = AgentConfig(
        data_dir=tmp_path / "data",
        personas_dir=pdir,
        skills_dir=sdir,
        admin_user_id="wxid_admin",
        group_cooldown_s=0.0,
        group_hourly_cap=0,
        output_dedup_window_s=0.0,
        group_prompt_dedup_window_s=0.0,
    )
    cfg.media_dir.mkdir(parents=True, exist_ok=True)
    db = Database(cfg.db_path)
    prov = _ScriptedProvider(responses)
    reg = ToolRegistry()
    register_all_tools(reg, config=cfg)
    rt = SessionRuntime(config=cfg, db=db, provider=prov, registry=reg)
    rt.sync_heartbeat(startup=True, self_nick="小助手")
    return rt, prov


def test_raw_silver_quote_image_resolution_and_cross_scope_isolation(tmp_path: Path) -> None:
    rt, prov = _make_rt(tmp_path)
    rt.set_group_enabled("gA@chatroom", True, display_name="A群")
    rt.set_group_enabled("gB@chatroom", True, display_name="B群")

    img_file = rt.config.media_dir / "img_test1001.jpg"
    img_file.write_bytes(b"\xff\xd8\xff\xe0fakejpeg")

    # 1. Group A receives an un-mentioned image with server_msg_id=1001
    ev_img = rt.handle_event(
        InboundEvent(
            event_id="evt-img-1001",
            conversation_id="gA@chatroom",
            is_group=True,
            sender_id="u_alice",
            sender_name="Alice",
            text="[用户发送了一张图片]",
            mentioned=False,
            media=(MediaAttachment(kind="image", mime="image/jpeg", local_path=str(img_file), media_id="img_1001"),),
            server_msg_id="1001",
            source_time=time.time() - 120.0,  # older than 60s recent window -> proves svrid lookup works!
            raw_msg_type="图片",
            account_id="bot_acct",
        )
    )
    assert ev_img.ambient_only

    # 2. Group A quotes svrid=1001 via raw type=57 appmsg XML -> resolves image & attaches to Vision!
    quote_xml = (
        "<msg><appmsg><type>57</type><title>@小助手 这是谁</title>"
        "<refermsg><type>3</type><svrid>1001</svrid><displayname>Alice</displayname><content/></refermsg>"
        "</appmsg></msg>"
    )
    ev_quote_a = rt.handle_event(
        InboundEvent(
            event_id="evt-q-a",
            conversation_id="gA@chatroom",
            is_group=True,
            sender_id="u_bob",
            sender_name="Bob",
            text="",
            mentioned=True,
            server_msg_id="1002",
            raw_msg_type="文件/链接/卡片",
            raw_payload=quote_xml,
            account_id="bot_acct",
        )
    )
    assert ev_quote_a.reason == "agent_replied"
    last_user_a = prov.calls[0]["messages"][-1]["content"]
    assert isinstance(last_user_a, list)
    assert any(p.get("type") == "image_url" for p in last_user_a)
    assert "img_1001" in str(last_user_a[0]["text"])

    # 3. Group B tries to quote svrid=1001 -> STRICTLY blocked from cross-scope resolution!
    ev_quote_b = rt.handle_event(
        InboundEvent(
            event_id="evt-q-b",
            conversation_id="gB@chatroom",
            is_group=True,
            sender_id="u_evil",
            sender_name="Evil",
            text="",
            mentioned=True,
            server_msg_id="2001",
            raw_msg_type="文件/链接/卡片",
            raw_payload=quote_xml,
            account_id="bot_acct",
        )
    )
    assert ev_quote_b.reason == "agent_replied"
    last_user_b = prov.calls[1]["messages"][-1]["content"]
    assert isinstance(last_user_b, str)  # NO image_url leaked from Group A!
    assert "img_1001" not in last_user_b

    # 4. Bot's own replies were also persisted into Silver (`is_bot=1`)
    with rt.db.read() as conn:
        bot_rows = conn.execute(
            "SELECT content, outbound_command_id FROM normalized_messages WHERE scope_id = 'group:gA@chatroom' AND is_bot = 1"
        ).fetchall()
    assert len(bot_rows) == 1 and bot_rows[0]["outbound_command_id"]
    rt.db.close()


def test_backfill_idempotency_and_zero_side_effects(tmp_path: Path) -> None:
    """Codex Pit #3 acceptance: old reminder backfilled twice = 1 Silver row, 0 tasks, 0 reminders."""
    rt, prov = _make_rt(tmp_path)
    rt.set_group_enabled("g1@chatroom", True, display_name="测试群")

    for i in range(2):
        out = rt.handle_event(
            InboundEvent(
                event_id=f"bf-evt-{i}",
                conversation_id="g1@chatroom",
                is_group=True,
                sender_id="wxid_admin",
                sender_name="admin",
                text="@小助手 /提醒 10分钟后 打卡",
                mentioned=True,
                server_msg_id="88888",
                source_time=time.time() - 86400.0,
                ingest_mode="backfill",
                raw_msg_type="文本",
                raw_payload="@小助手 /提醒 10分钟后 打卡",
            )
        )
        if i == 0:
            assert out.ambient_only and out.reason == "backfill_ingested"
        else:
            assert out.duplicate

    assert len(prov.calls) == 0
    with rt.db.read() as conn:
        n_silver = conn.execute("SELECT COUNT(*) FROM normalized_messages WHERE server_msg_id = '88888'").fetchone()[0]
        n_tasks = conn.execute("SELECT COUNT(*) FROM inbox_tasks").fetchone()[0]
        n_rem = conn.execute("SELECT COUNT(*) FROM reminders").fetchone()[0]
    assert n_silver == 1 and n_tasks == 0 and n_rem == 0
    rt.db.close()


def test_disabled_group_retains_zero_members_raw_and_silver(tmp_path: Path) -> None:
    rt, _ = _make_rt(tmp_path)
    out = rt.handle_event(
        InboundEvent(
            event_id="dis-1",
            conversation_id="g_off@chatroom",
            is_group=True,
            sender_id="u_secret",
            sender_name="SecretUser",
            text="私密聊天",
            mentioned=True,
            server_msg_id="999",
            raw_payload="私密聊天",
        )
    )
    assert not out.accepted and out.reason == "group_not_enabled"
    with rt.db.read() as conn:
        assert conn.execute("SELECT COUNT(*) FROM known_members WHERE scope_id = 'group:g_off@chatroom'").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM inbound_events WHERE scope_id = 'group:g_off@chatroom'").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM normalized_messages WHERE scope_id = 'group:g_off@chatroom'").fetchone()[0] == 0
    rt.db.close()


def test_read_time_folding_and_forward_xml_parsing() -> None:
    now = time.time()
    rows = [
        {"sender_name": "Alice", "content": "看这个图", "media_id": "img_1", "source_time": now - 20},
        {"sender_name": "Bob", "content": "牛逼", "source_time": now - 15},
        {"sender_name": "Bob", "content": "牛逼", "source_time": now - 14},
        {"sender_name": "Bob", "content": "牛逼", "source_time": now - 13},
        {"sender_name": "Alice", "content": "那怪不得慢", "source_time": now - 10},
        {"sender_name": "Bob", "content": "那怪不得慢", "source_time": now - 9},
        {"sender_name": "Dave", "content": "那怪不得慢", "source_time": now - 8},
    ]
    folded = fold_ambient_messages_for_view(rows, max_output=10)
    assert len(folded) == 3
    assert "[图片 #img_1]" in folded[0]
    assert "牛逼 (×3)" in folded[1]
    assert "Alice, Bob, Dave" in folded[2] and "那怪不得慢" in folded[2]

    fwd_xml = (
        "<msg><appmsg><type>19</type><title>群聊记录</title>"
        "<recorditem>&lt;recordinfo&gt;&lt;datalist&gt;"
        "&lt;dataitem datatype='1'&gt;&lt;sourcename&gt;Alice&lt;/sourcename&gt;&lt;datadesc&gt;第一句&lt;/datadesc&gt;&lt;/dataitem&gt;"
        "&lt;dataitem datatype='2'&gt;&lt;sourcename&gt;Bob&lt;/sourcename&gt;&lt;/dataitem&gt;"
        "&lt;/datalist&gt;&lt;/recordinfo&gt;</recorditem></appmsg></msg>"
    )
    parsed = parse_wechat_appmsg_xml(fwd_xml)
    assert parsed is not None and parsed.msg_type == "forward"
    assert "[Alice] 第一句" in parsed.content and "[Bob] [图片]" in parsed.content

    # Deeply nested matryoshka forwarded chat log (datatype=17 with <recordxml>),
    # including WeChat's real-world quirk `<msg><?xml version="1.0"?><appmsg>`
    nested_fwd_xml = (
        "<msg><?xml version=\"1.0\"?>\n<appmsg><type>19</type><title>群聊的聊天记录</title>"
        "<des>Nemo_: [聊天记录]</des>"
        "<recorditem><![CDATA[<recordinfo><datalist count='1'>"
        "<dataitem datatype='17'><datatitle>群聊的聊天记录</datatitle><sourcename>Nemo_</sourcename>"
        "<recordxml><recordinfo><datalist count='2'>"
        "<dataitem datatype='1'><sourcename>Alice</sourcename><datadesc>JEPA 论文很强</datadesc></dataitem>"
        "<dataitem datatype='1'><sourcename>Bob</sourcename><datadesc>视觉世界模型要起飞了</datadesc></dataitem>"
        "</datalist></recordinfo></recordxml>"
        "</dataitem></datalist></recordinfo>]]></recorditem></appmsg></msg>"
    )
    nested_parsed = parse_wechat_appmsg_xml(nested_fwd_xml)
    assert nested_parsed is not None and nested_parsed.msg_type == "forward"
    assert "[Nemo_] [嵌套聊天记录] 群聊的聊天记录（共2条）" in nested_parsed.content
    assert "  [Alice] JEPA 论文很强" in nested_parsed.content
    assert "  [Bob] 视觉世界模型要起飞了" in nested_parsed.content

    # Quoting a nested forwarded chat log preserves full unpacked text (not truncated to 300 chars)
    quote_fwd_xml = (
        "<msg><appmsg><type>57</type><title>@bot 总结一下</title>"
        "<refermsg><type>49</type><displayname>Alice</displayname><svrid>999</svrid>"
        f"<content>{nested_fwd_xml.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')}</content>"
        "</refermsg></appmsg></msg>"
    )
    quoted = parse_wechat_appmsg_xml(quote_fwd_xml)
    assert quoted is not None and quoted.msg_type == "quote"
    assert "JEPA 论文很强" in quoted.refer_fallback
    assert "视觉世界模型要起飞了" in quoted.refer_fallback


def test_core_primitives_search_history_inspect_media_and_skills(tmp_path: Path) -> None:
    img_path = tmp_path / "data" / "media" / "img_cafe.jpg"
    img_path.parent.mkdir(parents=True, exist_ok=True)
    img_path.write_bytes(b"\xff\xd8\xff\xe0fakejpeg")

    rt, prov = _make_rt(
        tmp_path,
        responses=[
            # Turn 1: LLM calls read_skill + search_history + inspect_media (objective mode, no question)
            LLMResponse(
                tool_calls=(
                    ToolCall(call_id="c1", name="read_skill", arguments={"skill_name": "group_insights"}),
                    ToolCall(call_id="c2", name="search_history", arguments={"query": "咖啡", "hours": 24}),
                    ToolCall(call_id="c3", name="inspect_media", arguments={"media_id": "img_cafe"}),
                ),
                finish_reason="tool_calls",
            ),
            # Nested Vision call inside inspect_media:
            LLMResponse(content="一杯拉花拿铁咖啡"),
            # Final assistant reply:
            LLMResponse(content="查到啦，Alice 刚发了一杯拿铁咖啡！"),
        ],
    )
    rt.set_group_enabled("g1@chatroom", True, display_name="测试群")

    # Seed Silver messages (one text + one image)
    rt.handle_event(InboundEvent("m1", "g1@chatroom", True, "u1", "Alice", "今天喝了超好喝的咖啡", False, server_msg_id="501"))
    rt.handle_event(
        InboundEvent(
            "m2",
            "g1@chatroom",
            True,
            "u1",
            "Alice",
            "[图片]",
            False,
            media=(MediaAttachment(kind="image", mime="image/jpeg", local_path=str(img_path), media_id="img_cafe"),),
            server_msg_id="502",
        )
    )

    out = rt.handle_event(InboundEvent("m3", "g1@chatroom", True, "u2", "Bob", "@小助手 帮我查下刚才咖啡和图片", True))
    assert out.reason == "agent_replied"
    assert "拿铁" in out.reply_text
    # Skill catalog was injected into system instructions
    assert "group_insights" in prov.calls[0]["instructions"]
    # inspect_media (objective mode) backfilled media_summary into Silver!
    with rt.db.read() as conn:
        msum = conn.execute(
            "SELECT media_summary FROM normalized_messages WHERE media_id = 'img_cafe'"
        ).fetchone()["media_summary"]
    assert "拿铁" in msum

    # Slash command `/查记录 咖啡` filters accurately using ctx.raw_args
    slash = rt.handle_event(InboundEvent("m4", "g1@chatroom", True, "u2", "Bob", "/查记录 咖啡", True))
    assert slash.reason == "command_handled" and "咖啡" in slash.reply_text
    rt.db.close()


def test_forget_tombstone_blocks_same_source_reextraction(tmp_path: Path) -> None:
    import pytest
    from wechat_agent.memory.service import ScopedMemory
    from wechat_agent.types import Scope

    rt, _ = _make_rt(tmp_path)
    scope = Scope("dm", "dm:wxid_admin", "wxid_admin")
    rt.get_or_create_scope(conversation_id="wxid_admin", is_group=False)
    mem = ScopedMemory(rt.db, scope)
    item = mem.add("不吃香菜", subject_id="wxid_admin", category="private", source_event_id="evt-src-1")
    ok, _ = mem.forget(item.id)
    assert ok
    with pytest.raises(ValueError, match="source_event_forgotten"):
        mem.add("不吃香菜", subject_id="wxid_admin", category="private", source_event_id="evt-src-1")
    # Different source_event_id is still allowed
    item2 = mem.add("不吃香菜", subject_id="wxid_admin", category="private", source_event_id="evt-src-2")
    assert item2.content == "不吃香菜"
    rt.db.close()


def test_single_flight_batch_drain_respects_actor_boundary(tmp_path: Path) -> None:
    gate = threading.Event()
    started = threading.Event()

    class _SlowProvider:
        def __init__(self) -> None:
            self.inputs: list[str] = []

        def chat(self, *, instructions: str, messages: Sequence[dict[str, Any]], tools: Sequence[dict[str, Any]] = (), timeout_s: float = 40.0, session_key: str = "") -> LLMResponse:
            txt = str(messages[-1]["content"])
            self.inputs.append(txt)
            if len(self.inputs) == 1:
                started.set()
                gate.wait(timeout=3.0)
            return LLMResponse(content=f"答复#{len(self.inputs)}")

    pdir = tmp_path / "personas"
    pdir.mkdir()
    (pdir / "assistant.md").write_text("---\nname: 助手\n---\n你是助手。", encoding="utf-8")
    cfg = AgentConfig(
        data_dir=tmp_path / "data",
        personas_dir=pdir,
        admin_user_id="wxid_admin",
        group_cooldown_s=0.0,
        group_hourly_cap=0,
        output_dedup_window_s=0.0,
        group_prompt_dedup_window_s=0.0,
    )
    db = Database(cfg.db_path)
    prov = _SlowProvider()
    reg = ToolRegistry()
    register_all_tools(reg, config=cfg)
    rt = SessionRuntime(config=cfg, db=db, provider=prov, registry=reg)
    rt.sync_heartbeat(startup=True, self_nick="小助手")
    rt.set_group_enabled("g1@chatroom", True, display_name="测试群")

    res_list: list[Any] = []
    lock = threading.Lock()

    def _run(ev: InboundEvent) -> None:
        r = rt.handle_event(ev)
        with lock:
            res_list.append((ev.event_id, r.reason))

    # T1 (u1) starts and holds _scope_lock inside SlowProvider
    t1 = threading.Thread(target=_run, args=(InboundEvent("sf-1", "g1@chatroom", True, "u1", "Alice", "@小助手 第一个问题", True),))
    t1.start()
    assert started.wait(timeout=2.0)

    # While T1 is running, u2 queues TWO follow-ups (T2 + T3) AND admin queues T4
    t2 = threading.Thread(target=_run, args=(InboundEvent("sf-2", "g1@chatroom", True, "u2", "Bob", "@小助手 Bob第一句", True),))
    t3 = threading.Thread(target=_run, args=(InboundEvent("sf-3", "g1@chatroom", True, "u2", "Bob", "@小助手 Bob第二句", True),))
    t4 = threading.Thread(target=_run, args=(InboundEvent("sf-4", "g1@chatroom", True, "wxid_admin", "admin", "@小助手 管理员独立提问", True),))
    t2.start()
    time.sleep(0.05)
    t3.start()
    time.sleep(0.05)
    t4.start()
    time.sleep(0.1)

    gate.set()
    for th in (t1, t2, t3, t4):
        th.join(timeout=5.0)

    # Same-speaker T2+T3 batched into 1 LLM turn; admin T4 ran strictly isolated! Total 3 calls (not 4).
    assert len(prov.inputs) == 3
    bob_turns = [x for x in prov.inputs if "Bob第一句" in x]
    assert len(bob_turns) == 1 and "Bob第二句" in bob_turns[0]
    assert all("管理员独立提问" not in x for x in bob_turns)
    reasons = dict(res_list)
    assert reasons["sf-1"] == "agent_replied"
    assert reasons["sf-4"] == "agent_replied"
    assert "batched_single_flight" in (reasons["sf-2"], reasons["sf-3"])
    db.close()


def test_eight_core_verbs_and_dynamic_skill_tool_mounting(tmp_path: Path) -> None:
    rt, prov = _make_rt(
        tmp_path,
        responses=[
            # 1. Ordinary chat: exact 8 core verbs (no group_wordcloud, no turtle_soup, no admin tools)
            LLMResponse(content="我是可莉呀！"),
            # 2. Indirect phrasing without trigger keyword: LLM calls read_skill("group_insights") -> mounts group_wordcloud on turn 2!
            LLMResponse(
                tool_calls=(ToolCall(call_id="rs1", name="read_skill", arguments={"skill_name": "group_insights"}),),
                finish_reason="tool_calls",
            ),
            LLMResponse(content="好哒，我先看看记录！"),
            # 3. Direct trigger keyword "词云": group_wordcloud is pre-mounted on turn 1!
            LLMResponse(content="词云马上来！"),
        ],
    )
    (rt.config.skills_dir / "group_insights.md").write_text(
        "---\nname: group_insights\ndescription: 复盘与词云\ntriggers: [词云, 复盘]\ntools: [group_wordcloud]\n---\n用 search_history + group_wordcloud。",
        encoding="utf-8",
    )
    rt.set_group_enabled("g8@chatroom", True, display_name="八动词群")

    # 1. Ordinary chat sees EXACTLY the 8 core verbs
    rt.handle_event(InboundEvent("v1", "g8@chatroom", True, "wxid_admin", "admin", "你是谁 你能干什么", True))
    base_names = sorted(t["function"]["name"] for t in prov.calls[0]["tools"])
    assert base_names == [
        "inspect_media",
        "memory",
        "read_skill",
        "read_url",
        "reminder",
        "search_history",
        "send_sticker",
        "web_search",
    ]

    # 2. Dynamic mounting via read_skill mid-loop
    rt.handle_event(InboundEvent("v2", "g8@chatroom", True, "u1", "Alice", "帮我看看今天大家热聊的话题图", True))
    turn1_tools = {t["function"]["name"] for t in prov.calls[1]["tools"]}
    turn2_tools = {t["function"]["name"] for t in prov.calls[2]["tools"]}
    assert "group_wordcloud" not in turn1_tools
    assert "group_wordcloud" in turn2_tools

    # 3. Trigger keyword pre-mounts group_wordcloud on turn 1
    rt.handle_event(InboundEvent("v3", "g8@chatroom", True, "u1", "Alice", "帮我画个词云", True))
    trig_tools = {t["function"]["name"] for t in prov.calls[3]["tools"]}
    assert "group_wordcloud" in trig_tools
    rt.db.close()


def test_search_history_utc8_all_time_and_combined_legacy_stats(tmp_path: Path) -> None:
    from wechat_agent.core.tools import ToolContext
    from wechat_agent.memory.service import ScopedMemory
    from wechat_agent.types import Actor, Scope

    rt, _ = _make_rt(tmp_path)
    rt.set_group_enabled("gtz@chatroom", True, display_name="时区群")
    scope = Scope("group", "group:gtz@chatroom", "gtz@chatroom", display_name="时区群")
    # 2026-12-12 04:07:00 UTC == 2026-12-12 12:07:00 UTC+8 (Beijing Time)
    ts_utc = 1797048420.0
    old_ts = ts_utc - 200 * 3600.0  # > 7 days ago

    with rt.db.transaction() as conn:
        conn.execute(
            "INSERT INTO group_messages (scope_id, event_id, sender_id, sender_name, content, is_bot, created_at) VALUES (?, ?, ?, ?, ?, 0, ?)",
            (scope.scope_id, "leg-old", "u1", "alice", "很久以前的发言", old_ts),
        )
        conn.execute(
            "INSERT INTO normalized_messages (event_id, account_id, scope_id, server_msg_id, sender_id, sender_name, is_bot, msg_type, content, source_time, created_at) VALUES (?, '', ?, '', ?, ?, 0, 'text', ?, ?, ?)",
            ("sil-1", scope.scope_id, "u1", "alice", "12点07分的发言", ts_utc, ts_utc),
        )
        conn.execute(
            "INSERT INTO normalized_messages (event_id, account_id, scope_id, server_msg_id, sender_id, sender_name, is_bot, msg_type, content, source_time, created_at) VALUES (?, '', ?, '', 'bot', '小助手', 1, 'text', '机器人回复', ?, ?)",
            ("sil-bot", scope.scope_id, ts_utc + 1, ts_utc + 1),
        )

    spec = rt.registry.get("search_history")
    assert spec is not None
    ctx = ToolContext(
        scope=scope,
        actor=Actor("user", "u1", "alice"),
        memory=ScopedMemory(rt.db, scope),
        db=rt.db,
        registry=rt.registry,
        source="llm",
        config=rt.config,
    )
    # hours=0 fetches ALL history including >7d legacy rows, formatted in UTC+8 (12:07, not 04:07!)
    res_all = spec.handler(ctx, {"hours": 0, "limit": 100})
    assert res_all.ok
    assert res_all.data["total_matched"] == 3
    assert "[12-12 12:07 alice] 12点07分的发言" in res_all.display_text
    assert "12-12 04:07" not in res_all.display_text
    assert "很久以前的发言" in res_all.display_text
    assert "小助手(机器人)" in res_all.display_text
    assert "alice(2)" in res_all.display_text  # Combined Silver + legacy stats!

    # Filtering by sender_name excludes bot rows and includes all human rows
    res_alice = spec.handler(ctx, {"sender_name": "alice", "hours": 0, "limit": 100})
    assert res_alice.data["total_matched"] == 2
    assert "机器人回复" not in res_alice.display_text
    rt.db.close()
