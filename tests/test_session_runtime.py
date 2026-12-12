"""Tests for SessionRuntime: whitelist, ambient, RBAC /help, rate limit, and idempotency."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from wechat_agent.config import AgentConfig
from wechat_agent.core.session import SessionRuntime
from wechat_agent.core.tools import ToolRegistry
from wechat_agent.storage.db import Database
from wechat_agent.tools.builtin import register_builtin_tools
from wechat_agent.types import InboundEvent, LLMResponse


class DummyProvider:
    def __init__(self) -> None:
        self.count = 0

    def chat(
        self,
        *,
        instructions: str,
        messages: Sequence[dict[str, Any]],
        tools: Sequence[dict[str, Any]] = (),
        timeout_s: float = 40.0,
        session_key: str = "",
    ) -> LLMResponse:
        self.count += 1
        return LLMResponse(content=f"AI回复#{self.count}")


def _make(tmp_path: Path, **kwargs: Any) -> tuple[SessionRuntime, DummyProvider]:
    pdir = tmp_path / "personas"
    pdir.mkdir()
    (pdir / "assistant.txt").write_text("测试", encoding="utf-8")
    cfg = AgentConfig(
        data_dir=tmp_path / "data",
        personas_dir=pdir,
        admin_user_id="wxid_admin",
        **kwargs,
    )
    db = Database(cfg.db_path)
    prov = DummyProvider()
    reg = ToolRegistry()
    register_builtin_tools(reg, personas_dir=pdir, default_persona="assistant")
    return SessionRuntime(config=cfg, db=db, provider=prov, registry=reg), prov


def test_rbac_help_differs_between_admin_and_member(tmp_path: Path) -> None:
    rt, _ = _make(tmp_path)
    rt.set_group_enabled("grp@chatroom", True, display_name="测试群")

    admin_help = rt.handle_event(
        InboundEvent(
            event_id="h-admin",
            conversation_id="grp@chatroom",
            is_group=True,
            sender_id="wxid_admin",
            sender_name="admin",
            text="/help",
            mentioned=True,
        )
    )
    member_help = rt.handle_event(
        InboundEvent(
            event_id="h-mem",
            conversation_id="grp@chatroom",
            is_group=True,
            sender_id="wxid_guest",
            sender_name="小张",
            text="/help",
            mentioned=True,
        )
    )
    assert "/开群" in admin_help.reply_text
    assert "/记人" in admin_help.reply_text
    assert "/开群" not in member_help.reply_text
    assert "/记人" not in member_help.reply_text
    assert "/运势" in member_help.reply_text

    # Non-admin attempting admin command is rejected cleanly
    denied = rt.handle_event(
        InboundEvent(
            event_id="deny-1",
            conversation_id="grp@chatroom",
            is_group=True,
            sender_id="wxid_guest",
            sender_name="小张",
            text="/persona klee",
            mentioned=True,
        )
    )
    assert "超级管理员" in denied.reply_text


def test_duplicate_event_id_and_group_rate_limit(tmp_path: Path) -> None:
    rt, prov = _make(tmp_path, group_cooldown_s=60.0)
    rt.set_group_enabled("grp@chatroom", True, display_name="测试群")

    # Ambient message is recorded without calling LLM
    amb = rt.handle_event(
        InboundEvent(
            event_id="g-amb",
            conversation_id="grp@chatroom",
            is_group=True,
            sender_id="wxid_guest",
            sender_name="小张",
            text="随便聊聊",
            mentioned=False,
        )
    )
    assert amb.ambient_only is True
    assert prov.count == 0

    # First @ reply succeeds
    first = rt.handle_event(
        InboundEvent(
            event_id="g-at-1",
            conversation_id="grp@chatroom",
            is_group=True,
            sender_id="wxid_guest",
            sender_name="小张",
            text="在吗",
            mentioned=True,
        )
    )
    assert first.reply_text == "AI回复#1"
    assert len(first.outbound_ids) == 1

    # Exact duplicate event_id is ignored
    dup = rt.handle_event(
        InboundEvent(
            event_id="g-at-1",
            conversation_id="grp@chatroom",
            is_group=True,
            sender_id="wxid_guest",
            sender_name="小张",
            text="在吗",
            mentioned=True,
        )
    )
    assert dup.duplicate is True
    assert prov.count == 1

    # Immediate second non-admin @ hits cooldown before calling LLM
    rl = rt.handle_event(
        InboundEvent(
            event_id="g-at-2",
            conversation_id="grp@chatroom",
            is_group=True,
            sender_id="wxid_guest",
            sender_name="小张",
            text="再问一次",
            mentioned=True,
        )
    )
    assert rl.rate_limited is True
    assert prov.count == 1


def test_burst_coalescing_dedup_and_stale_backlog_guard(tmp_path: Path) -> None:
    import threading
    import time

    personas_dir = tmp_path / "personas"
    personas_dir.mkdir()
    (personas_dir / "assistant.md").write_text("---\nname: 可莉\naliases: [可莉]\n---\n助手", encoding="utf-8")

    cfg = AgentConfig(
        data_dir=tmp_path / "data",
        personas_dir=personas_dir,
        admin_user_id="wxid_admin",
        group_cooldown_s=0.0,
        burst_quiet_s=0.25,
        burst_max_wait_s=1.0,
        stale_event_s=120.0,
    )
    db = Database(cfg.db_path)
    seen_inputs: list[str] = []

    class _CapProvider:
        def chat(self, *, instructions: str, messages: Any, tools: Any = (), timeout_s: float = 40.0, session_key: str = "") -> LLMResponse:
            seen_inputs.append(str(messages[-1]["content"]))
            return LLMResponse(content="合并后只回一次！")

    reg = ToolRegistry()
    register_builtin_tools(reg, personas_dir=personas_dir, default_persona="assistant")
    rt = SessionRuntime(config=cfg, db=db, provider=_CapProvider(), registry=reg)
    rt.set_group_enabled("grp@chatroom", True, display_name="测试群")

    # 1. Stale offline message (10 minutes old) is recorded as ambient but NOT replied to
    stale_out = rt.handle_event(
        InboundEvent(
            event_id="stale-1",
            conversation_id="grp@chatroom",
            is_group=True,
            sender_id="wxid_admin",
            sender_name="admin",
            text="可莉在吗",
            mentioned=True,
            timestamp=time.time() - 600.0,
        )
    )
    assert stale_out.ambient_only and stale_out.reason == "stale_backlog_skipped"
    assert len(seen_inputs) == 0

    # 2. Rapid 5-message burst with exact duplicates collapses into ONE single LLM call & ONE reply
    burst_texts = ["可莉", "可莉", "可莉", "可莉你在吗", "可莉 词云"]
    outcomes: list[Any] = []
    lock = threading.Lock()

    def _send(idx: int, txt: str) -> None:
        out = rt.handle_event(
            InboundEvent(
                event_id=f"burst-{idx}",
                conversation_id="grp@chatroom",
                is_group=True,
                sender_id="wxid_admin",
                sender_name="admin",
                text=txt,
                mentioned=True,
                timestamp=time.time(),
            )
        )
        with lock:
            outcomes.append(out)

    threads = []
    for i, t in enumerate(burst_texts):
        th = threading.Thread(target=_send, args=(i, t))
        th.start()
        threads.append(th)
        time.sleep(0.03)
    for th in threads:
        th.join(timeout=5.0)

    replied = [o for o in outcomes if o.reason == "agent_replied"]
    coalesced = [o for o in outcomes if o.reason == "coalesced_into_burst"]
    assert len(replied) == 1
    assert len(coalesced) == 4
    assert len(seen_inputs) == 1
    # Exact repeats of "可莉" collapsed to 1 occurrence while keeping distinct lines
    assert seen_inputs[0].count("可莉") == 3  # "可莉" + "可莉你在吗" + "可莉 词云"
    assert "可莉你在吗" in seen_inputs[0] and "可莉 词云" in seen_inputs[0]
    db.close()


def test_group_repeater_wave_and_no_cooldown(tmp_path: Path) -> None:
    personas_dir = tmp_path / "personas"
    personas_dir.mkdir()
    (personas_dir / "klee.md").write_text(
        "---\nname: 可莉\naliases: [可莉]\n---\n你是可莉。",
        encoding="utf-8",
    )
    cfg = AgentConfig(
        data_dir=tmp_path / "data",
        personas_dir=personas_dir,
        default_persona="klee",
        admin_user_id="wxid_admin",
        group_cooldown_s=0.0,
        group_hourly_cap=0,
        proactive_cooldown_s=0.0,
        repeater_min_senders=3,
    )
    db = Database(cfg.db_path)
    planner_calls = 0
    reply_calls = 0

    class _PlannerProv:
        def chat(self, **kwargs: Any) -> LLMResponse:
            nonlocal planner_calls
            planner_calls += 1
            return LLMResponse(content='{"action":"reply","reason":"3人玩梗","hint":"顺着玩一句"}')

    class _ReplyProv:
        def chat(self, **kwargs: Any) -> LLMResponse:
            nonlocal reply_calls
            reply_calls += 1
            return LLMResponse(content=f"可莉也来凑热闹第{reply_calls}次！")

    from wechat_agent.tools.schedule_tools import register_schedule_tools

    reg = ToolRegistry()
    register_builtin_tools(reg, personas_dir=personas_dir, default_persona="klee")
    register_schedule_tools(reg)
    rt = SessionRuntime(
        config=cfg,
        db=db,
        provider=_ReplyProv(),
        planner_provider=_PlannerProv(),
        registry=reg,
    )
    rt.set_group_enabled("grp@chatroom", True, display_name="测试群")

    # 1. With chime_enabled=0 (default), 3 distinct speakers repeating stays ambient (0 LLM calls)
    r1 = rt.handle_event(InboundEvent("rep-1", "grp@chatroom", True, "u1", "Alice", "那怪不得慢", False))
    r2 = rt.handle_event(InboundEvent("rep-2", "grp@chatroom", True, "u2", "Bob", "那怪不得慢", False))
    r3 = rt.handle_event(InboundEvent("rep-3", "grp@chatroom", True, "u3", "Carl", "那怪不得慢", False))
    assert r1.ambient_only and r2.ambient_only and r3.ambient_only
    assert planner_calls == 0 and reply_calls == 0

    # 2. Enable /插话 on
    en = rt.handle_event(InboundEvent("rep-en", "grp@chatroom", True, "wxid_admin", "admin", "/插话 on", True))
    assert en.reason == "command_handled"

    # 3. Same user repeating twice or only 2 distinct speakers does NOT trigger (threshold = 3)
    s1 = rt.handle_event(InboundEvent("rep-s1", "grp@chatroom", True, "u1", "Alice", "确实离谱", False))
    s2 = rt.handle_event(InboundEvent("rep-s2", "grp@chatroom", True, "u1", "Alice", "确实离谱", False))
    s3 = rt.handle_event(InboundEvent("rep-s3", "grp@chatroom", True, "u2", "Bob", "确实离谱", False))
    assert s1.ambient_only and s2.ambient_only and s3.ambient_only
    assert planner_calls == 0 and reply_calls == 0

    # 4. 3rd distinct user triggers Left-Brain -> Right-Brain once; 4th user in same wave does NOT double-fire
    w1 = rt.handle_event(InboundEvent("rep-w1", "grp@chatroom", True, "u3", "Carl", "确实离谱", False))
    assert w1.reason == "group_repeater"
    assert w1.reply_text == "可莉也来凑热闹第1次！"
    w2 = rt.handle_event(InboundEvent("rep-w2", "grp@chatroom", True, "u4", "Dave", "确实离谱", False))
    assert w2.ambient_only
    assert planner_calls == 1 and reply_calls == 1

    # 5. A new wave with 3 speakers triggers again when proactive_cooldown_s=0
    rt.handle_event(InboundEvent("rep-n1", "grp@chatroom", True, "u1", "Alice", "吃饭去了", False))
    rt.handle_event(InboundEvent("rep-n2", "grp@chatroom", True, "u2", "Bob", "吃饭去了", False))
    w3 = rt.handle_event(InboundEvent("rep-n3", "grp@chatroom", True, "u3", "Carl", "吃饭去了", False))
    assert w3.reason == "group_repeater"
    assert w3.reply_text == "可莉也来凑热闹第2次！"
    assert planner_calls == 2 and reply_calls == 2
    db.close()


def test_output_dedup_empty_mention_filler_and_unlimited_rate(tmp_path: Path) -> None:
    personas_dir = tmp_path / "personas"
    personas_dir.mkdir()
    (personas_dir / "assistant.md").write_text("---\nname: 助手\n---\n你是助手。", encoding="utf-8")
    cfg = AgentConfig(
        data_dir=tmp_path / "data",
        personas_dir=personas_dir,
        admin_user_id="wxid_admin",
        group_cooldown_s=0.0,
        group_hourly_cap=0,
        output_dedup_window_s=45.0,
        empty_mention_quiet_s=0.01,
    )
    db = Database(cfg.db_path)
    scripted = [
        "可莉是西风骑士团的火花骑士哦！",
        "可莉是西风骑士团的火花骑士哦！",  # exact duplicate -> suppress
        "可莉是西风骑士团的火花骑士呀！",  # near-duplicate (bigram jaccard >= 0.80) -> suppress
        "今天蒙德城天气很好，一起去星落湖炸鱼吧！",  # distinct -> allow
    ]

    class _SeqProvider:
        def __init__(self) -> None:
            self.calls = 0

        def chat(self, **kwargs: Any) -> LLMResponse:
            txt = scripted[self.calls]
            self.calls += 1
            return LLMResponse(content=txt)

    class _PlannerProvider:
        def __init__(self) -> None:
            self.calls: list[Any] = []

        def chat(self, **kwargs: Any) -> LLMResponse:
            self.calls.append(kwargs)
            return LLMResponse(content='{"action":"reply","reason":"empty_mention_unanswered","hint":"简短回应"}')

    prov = _SeqProvider()
    planner = _PlannerProvider()
    reg = ToolRegistry()
    register_builtin_tools(reg, personas_dir=personas_dir, default_persona="assistant")
    rt = SessionRuntime(
        config=cfg, db=db, provider=prov, registry=reg, planner_provider=planner
    )
    rt.sync_heartbeat(startup=True, self_nick="星际派蒙")
    rt.set_group_enabled("grp@chatroom", True, display_name="测试群")

    # 1. Empty @ mention is NOT dropped — it is semantically gated by Left-Brain, then AgentLoop.
    empty_at = rt.handle_event(InboundEvent("e-0", "grp@chatroom", True, "u1", "Dave", "@星际派蒙", True))
    assert empty_at.reason == "agent_replied" and len(empty_at.outbound_ids) == 1
    assert prov.calls == 1
    assert len(planner.calls) == 1
    assert "触发信号：empty_mention" in str(planner.calls[0]["messages"][-1]["content"])

    # 2. Exact duplicate & near-duplicate outbound replies within 45s are suppressed (even for different prompts)
    o2 = rt.handle_event(InboundEvent("e-2", "grp@chatroom", True, "u2", "Bob", "@星际派蒙 介绍一下你自己", True))
    assert o2.reason == "outbound_deduped" and not o2.outbound_ids

    o3 = rt.handle_event(InboundEvent("e-3", "grp@chatroom", True, "u3", "Alice", "@星际派蒙 你是哪位来着", True))
    assert o3.reason == "outbound_deduped" and not o3.outbound_ids

    # 3. Distinct reply passes cleanly (unlimited VPS rate-limit allows immediate non-admin follow-ups)
    o4 = rt.handle_event(InboundEvent("e-4", "grp@chatroom", True, "u2", "Bob", "@星际派蒙 今天干嘛", True))
    assert o4.reason == "agent_replied" and len(o4.outbound_ids) == 1
    db.close()


def test_group_cross_speaker_same_prompt_coalesce_and_dedup(tmp_path: Path) -> None:
    import threading
    import time

    personas_dir = tmp_path / "personas"
    personas_dir.mkdir()
    (personas_dir / "assistant.md").write_text("---\nname: 助手\n---\n你是助手。", encoding="utf-8")
    cfg = AgentConfig(
        data_dir=tmp_path / "data",
        personas_dir=personas_dir,
        admin_user_id="wxid_admin",
        group_cooldown_s=0.0,
        group_hourly_cap=0,
        burst_quiet_s=0.25,
        burst_max_wait_s=1.0,
        group_prompt_dedup_window_s=15.0,
    )
    db = Database(cfg.db_path)
    seen_inputs: list[str] = []

    class _CapProvider:
        def chat(self, *, instructions: str, messages: Any, tools: Any = (), timeout_s: float = 40.0, session_key: str = "") -> LLMResponse:
            seen_inputs.append(str(messages[-1]["content"]))
            return LLMResponse(content=f"统一回复#{len(seen_inputs)}")

    reg = ToolRegistry()
    register_builtin_tools(reg, personas_dir=personas_dir, default_persona="assistant")
    rt = SessionRuntime(config=cfg, db=db, provider=_CapProvider(), registry=reg)
    rt.sync_heartbeat(startup=True, self_nick="星际派蒙")
    rt.set_group_enabled("grp@chatroom", True, display_name="测试群")

    # 1. Dave and Bob send identical @ question within 50ms -> coalesced into ONE LLM call with both names
    outcomes: list[Any] = []
    lock = threading.Lock()

    def _send(eid: str, uid: str, uname: str, txt: str) -> None:
        out = rt.handle_event(
            InboundEvent(eid, "grp@chatroom", True, uid, uname, txt, True, timestamp=time.time())
        )
        with lock:
            outcomes.append(out)

    t1 = threading.Thread(target=_send, args=("cp-1", "u_dave", "Dave", "@星际派蒙 今天天气怎么样？"))
    t2 = threading.Thread(target=_send, args=("cp-2", "u_bob", "Bob", "@星际派蒙 今天天气怎么样？"))
    t1.start()
    time.sleep(0.05)
    t2.start()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)

    replied = [o for o in outcomes if o.reason == "agent_replied"]
    coalesced = [o for o in outcomes if o.reason == "coalesced_into_group_burst"]
    assert len(replied) == 1
    assert len(coalesced) == 1
    assert len(seen_inputs) == 1
    assert "Dave" in seen_inputs[0] and "Bob" in seen_inputs[0]

    # 2. admin sends the same @ question 1s later (within 15s window) -> deduped at 0 LLM cost
    o3 = rt.handle_event(
        InboundEvent("cp-3", "grp@chatroom", True, "wxid_admin", "admin", "@星际派蒙 今天天气怎么样？", True, timestamp=time.time())
    )
    assert o3.ambient_only and o3.reason == "group_same_prompt_deduped"
    assert len(seen_inputs) == 1

    # 3. Different question immediately succeeds
    o4 = rt.handle_event(
        InboundEvent("cp-4", "grp@chatroom", True, "wxid_admin", "admin", "@星际派蒙 晚饭吃什么", True, timestamp=time.time())
    )
    assert o4.reason == "agent_replied" and len(seen_inputs) == 2
    db.close()


def test_group_recent_image_attached_to_followup_mention(tmp_path: Path) -> None:
    from wechat_agent.types import MediaAttachment

    personas_dir = tmp_path / "personas"
    personas_dir.mkdir()
    (personas_dir / "assistant.md").write_text("---\nname: 助手\n---\n你是助手。", encoding="utf-8")
    img_path = tmp_path / "sample.jpg"
    img_path.write_bytes(b"\xff\xd8\xff\xe0fakejpeg")

    cfg = AgentConfig(
        data_dir=tmp_path / "data",
        personas_dir=personas_dir,
        admin_user_id="wxid_admin",
        group_cooldown_s=0.0,
        group_hourly_cap=0,
    )
    db = Database(cfg.db_path)
    seen_contents: list[Any] = []

    class _VisionCapProvider:
        def chat(self, *, instructions: str, messages: Any, tools: Any = (), timeout_s: float = 40.0, session_key: str = "") -> LLMResponse:
            seen_contents.append(messages[-1]["content"])
            return LLMResponse(content=f"看到了第{len(seen_contents)}次！")

    reg = ToolRegistry()
    register_builtin_tools(reg, personas_dir=personas_dir, default_persona="assistant")
    rt = SessionRuntime(config=cfg, db=db, provider=_VisionCapProvider(), registry=reg)
    rt.sync_heartbeat(startup=True, self_nick="星际派蒙")
    rt.set_group_enabled("grp@chatroom", True, display_name="测试群")

    # 1. Alice posts an un-mentioned photo in the group -> ambient only, but cached for 60s
    img_ev = rt.handle_event(
        InboundEvent(
            event_id="img-1",
            conversation_id="grp@chatroom",
            is_group=True,
            sender_id="u_alice",
            sender_name="Alice",
            text="[用户发送了一张图片]",
            mentioned=False,
            media=(MediaAttachment(kind="image", mime="image/jpeg", local_path=str(img_path)),),
        )
    )
    assert img_ev.ambient_only

    # 2. Alice immediately follows up with @bot text (no media on this message) -> image auto-attached!
    q1 = rt.handle_event(
        InboundEvent("img-2", "grp@chatroom", True, "u_alice", "Alice", "@星际派蒙 这张图说的是谁", True)
    )
    assert q1.reason == "agent_replied"
    assert isinstance(seen_contents[0], list)
    assert any(p.get("type") == "image_url" for p in seen_contents[0])

    # 3. Another member (Bob) also asks about the photo within 60s -> image auto-attached via hint regex!
    q2 = rt.handle_event(
        InboundEvent("img-3", "grp@chatroom", True, "u_bob", "Bob", "@星际派蒙 帮我认一下上面是谁", True)
    )
    assert q2.reason == "agent_replied"
    assert isinstance(seen_contents[1], list)
    assert any(p.get("type") == "image_url" for p in seen_contents[1])

    # 4. Another member asking an unrelated question does NOT get the image attached
    q3 = rt.handle_event(
        InboundEvent("img-4", "grp@chatroom", True, "u_bob", "Bob", "@星际派蒙 明天下雨吗", True)
    )
    assert q3.reason == "agent_replied"
    assert isinstance(seen_contents[2], str)
    db.close()
