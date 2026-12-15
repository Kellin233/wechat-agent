"""Issue #7: pure empty-@ dedicated debounce and queued-followup Left-Brain gating.

Covers:
1. A bare @ followed by the same sender's text within the dedicated window merges into
   exactly one AgentLoop turn and one outbound.
2. A question that is still being answered when a bare @ arrives is labelled
   `queued_followup`; if the planner says skip (the latest bot reply already answered it)
   there is no second AgentLoop call and no second outbound.
3. A bare @ with no recent bot reply is labelled `empty_mention`; the planner may reply
   normally, so it is never silently dropped.
4. A non-empty @ keeps the existing direct path and never calls the planner.
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any, Sequence

from wechat_agent.config import AgentConfig
from wechat_agent.core.session import SessionRuntime
from wechat_agent.core.tools import ToolRegistry
from wechat_agent.storage.db import Database
from wechat_agent.tools.builtin import register_builtin_tools
from wechat_agent.types import InboundEvent, LLMResponse, MediaAttachment

GROUP_ID = "g1@chatroom"
BOT_NICK = "测试助手"


class MainProvider:
    """Right-Brain provider: records calls and optionally blocks until released."""

    def __init__(
        self,
        reply: str = "好的，我在。",
        *,
        blocking: bool = False,
    ) -> None:
        self.reply = reply
        self.calls: list[dict[str, Any]] = []
        self.started = threading.Event()
        self.release = threading.Event()
        self.blocking = blocking

    def chat(self, **kwargs: Any) -> LLMResponse:
        self.calls.append(kwargs)
        if self.blocking:
            self.started.set()
            assert self.release.wait(10.0), "main provider was never released"
        return LLMResponse(content=self.reply)


class PlannerProvider:
    """Left-Brain provider returning a fixed JSON decision and recording payloads."""

    def __init__(self, action: str = "reply") -> None:
        self.action = action
        self.calls: list[dict[str, Any]] = []

    def chat(self, **kwargs: Any) -> LLMResponse:
        self.calls.append(kwargs)
        return LLMResponse(
            content=json.dumps(
                {"action": self.action, "reason": f"test_{self.action}"}, ensure_ascii=False
            )
        )


def _make_runtime(
    tmp_path: Path,
    *,
    main: MainProvider,
    planner: PlannerProvider,
    **overrides: Any,
) -> SessionRuntime:
    personas_dir = tmp_path / "personas"
    personas_dir.mkdir()
    (personas_dir / "assistant.md").write_text("---\nname: 助手\n---\n你是助手。", encoding="utf-8")
    cfg = AgentConfig(
        data_dir=tmp_path / "data",
        personas_dir=personas_dir,
        admin_user_id="wxid_admin",
        group_cooldown_s=0.0,
        group_hourly_cap=0,
        burst_quiet_s=0.0,
        burst_max_wait_s=1.0,
        empty_mention_quiet_s=0.05,
        output_dedup_window_s=0.0,
        group_prompt_dedup_window_s=0.0,
        **overrides,
    )
    db = Database(cfg.db_path)
    registry = ToolRegistry()
    register_builtin_tools(registry, personas_dir=personas_dir, default_persona="assistant")
    rt = SessionRuntime(
        config=cfg, db=db, provider=main, registry=registry, planner_provider=planner
    )
    rt.sync_heartbeat(startup=True, self_nick=BOT_NICK)
    rt.set_group_enabled(GROUP_ID, True, display_name="合成测试群")
    return rt


def _event(
    event_id: str,
    text: str,
    *,
    mentioned: bool,
    sender: str = "u1",
    mentioned_user_ids: Sequence[str] = (),
) -> InboundEvent:
    return InboundEvent(
        event_id=event_id,
        conversation_id=GROUP_ID,
        is_group=True,
        sender_id=sender,
        sender_name="合成测试用户 A",
        text=text,
        mentioned=mentioned,
        mentioned_user_ids=tuple(mentioned_user_ids),
        timestamp=time.time(),
    )


def _wait_buffer_registered(rt: SessionRuntime, timeout_s: float = 2.0) -> None:
    key = (f"group:{GROUP_ID}", "u1")
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        with rt._empty_mention_cond:
            if key in rt._empty_mention_buffers:
                return
        time.sleep(0.005)
    raise AssertionError("empty-mention buffer was never registered")


def _wait_buffer_drained(rt: SessionRuntime, timeout_s: float = 2.0) -> None:
    key = (f"group:{GROUP_ID}", "u1")
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        with rt._empty_mention_cond:
            if key not in rt._empty_mention_buffers:
                return
        time.sleep(0.005)
    raise AssertionError("empty-mention buffer was never drained")


def _outbound_count(db: Database) -> int:
    with db.read() as conn:
        return int(conn.execute("SELECT COUNT(*) FROM outbound_commands").fetchone()[0])


def _planner_payload(provider: PlannerProvider, index: int = 0) -> str:
    return str(provider.calls[index]["messages"][-1]["content"])


def test_empty_mention_then_text_merges_into_single_turn(tmp_path: Path) -> None:
    main = MainProvider(reply="收到，今晚一起打游戏。")
    planner = PlannerProvider(action="skip")
    rt = _make_runtime(tmp_path, main=main, planner=planner)

    outcomes: dict[str, Any] = {}

    def _bare_at() -> None:
        outcomes["bare"] = rt.handle_event(_event("em-1", f"@{BOT_NICK}", mentioned=True))

    leader = threading.Thread(target=_bare_at)
    leader.start()
    _wait_buffer_registered(rt)

    follower = rt.handle_event(_event("em-2", "今晚打游戏吗", mentioned=False))
    assert follower.reason == "coalesced_into_empty_mention"
    assert not follower.outbound_ids

    leader.join(5.0)
    assert not leader.is_alive()
    assert outcomes["bare"].reason == "agent_replied"
    assert len(outcomes["bare"].outbound_ids) == 1

    # One Right-Brain turn carrying the follow-up text; no Left-Brain gate on the merged turn.
    assert len(main.calls) == 1
    assert "今晚打游戏吗" in json.dumps(main.calls[0]["messages"], ensure_ascii=False)
    assert len(planner.calls) == 0
    assert _outbound_count(rt.db) == 1
    rt.db.close()


def test_empty_mention_then_image_merges_into_single_turn(tmp_path: Path) -> None:
    main = MainProvider(reply="这张图我看过了。")
    planner = PlannerProvider(action="skip")
    rt = _make_runtime(tmp_path, main=main, planner=planner)

    image_path = tmp_path / "synthetic.png"
    image_path.write_bytes(
        b"\x89PNG\r\n\x1a\n" + b"\x00" * 64
    )
    outcomes: dict[str, Any] = {}

    def _bare_at() -> None:
        outcomes["bare"] = rt.handle_event(_event("em-img-1", f"@{BOT_NICK}", mentioned=True))

    leader = threading.Thread(target=_bare_at)
    leader.start()
    _wait_buffer_registered(rt)

    follower = rt.handle_event(
        InboundEvent(
            event_id="em-img-2",
            conversation_id=GROUP_ID,
            is_group=True,
            sender_id="u1",
            sender_name="合成测试用户 A",
            text="",
            mentioned=False,
            media=(MediaAttachment(kind="image", mime="image/png", local_path=str(image_path)),),
            timestamp=time.time(),
        )
    )
    assert follower.reason == "coalesced_into_empty_mention"
    assert not follower.outbound_ids

    leader.join(5.0)
    assert not leader.is_alive()
    assert outcomes["bare"].reason == "agent_replied"
    assert len(outcomes["bare"].outbound_ids) == 1
    assert len(main.calls) == 1
    assert "[图片]" in json.dumps(main.calls[0]["messages"], ensure_ascii=False)
    assert len(planner.calls) == 0
    assert _outbound_count(rt.db) == 1
    rt.db.close()


def test_queued_followup_after_bot_reply_is_skipped(tmp_path: Path) -> None:
    main = MainProvider(reply="今晚适合在家打游戏", blocking=True)
    planner = PlannerProvider(action="skip")
    rt = _make_runtime(tmp_path, main=main, planner=planner)

    question_outcomes: dict[str, Any] = {}
    empty_outcomes: dict[str, Any] = {}

    def _question() -> None:
        question_outcomes["q"] = rt.handle_event(
            _event("q-1", f"@{BOT_NICK} 今晚适合打游戏吗", mentioned=True)
        )

    question = threading.Thread(target=_question)
    question.start()
    assert main.started.wait(5.0), "question turn never reached the right brain"

    # The bare @ arrives while the question turn is still holding the scope lock.
    def _bare_at() -> None:
        empty_outcomes["e"] = rt.handle_event(_event("em-q", f"@{BOT_NICK}", mentioned=True))

    empty = threading.Thread(target=_bare_at)
    empty.start()
    _wait_buffer_drained(rt)
    time.sleep(0.03)  # let the bare @ block on the scope lock held by the question turn

    main.release.set()
    question.join(5.0)
    empty.join(5.0)
    assert not question.is_alive() and not empty.is_alive()

    assert question_outcomes["q"].reason == "agent_replied"
    assert len(question_outcomes["q"].outbound_ids) == 1

    # The queued empty @ is judged by the Left-Brain, which sees the fresh bot reply and skips.
    assert empty_outcomes["e"].reason == "planner_skip"
    assert len(planner.calls) == 1
    payload = _planner_payload(planner)
    assert "触发信号：queued_followup" in payload
    assert "今晚适合在家打游戏" in payload
    assert len(main.calls) == 1
    assert _outbound_count(rt.db) == 1
    rt.db.close()


def test_bare_empty_mention_without_recent_reply_can_reply(tmp_path: Path) -> None:
    main = MainProvider(reply="我在，需要我做什么？")
    planner = PlannerProvider(action="reply")
    rt = _make_runtime(tmp_path, main=main, planner=planner)

    outcome = rt.handle_event(_event("em-2", f"@{BOT_NICK}", mentioned=True))
    assert outcome.reason == "agent_replied"
    assert len(outcome.outbound_ids) == 1

    assert len(planner.calls) == 1
    assert "触发信号：empty_mention" in _planner_payload(planner)
    assert len(main.calls) == 1
    assert _outbound_count(rt.db) == 1
    rt.db.close()


def test_non_empty_mention_bypasses_planner(tmp_path: Path) -> None:
    main = MainProvider(reply="你好呀")
    planner = PlannerProvider(action="skip")
    rt = _make_runtime(tmp_path, main=main, planner=planner)

    outcome = rt.handle_event(_event("at-1", f"@{BOT_NICK} 你好", mentioned=True))
    assert outcome.reason == "agent_replied"
    assert len(outcome.outbound_ids) == 1
    assert len(planner.calls) == 0
    assert len(main.calls) == 1
    rt.db.close()


def test_empty_mention_window_default_is_configurable(tmp_path: Path) -> None:
    assert AgentConfig(data_dir=tmp_path, personas_dir=tmp_path).empty_mention_quiet_s == 2.5
    overridden = AgentConfig(
        data_dir=tmp_path, personas_dir=tmp_path, empty_mention_quiet_s=0.3
    )
    assert overridden.empty_mention_quiet_s == 0.3


def test_only_other_member_mention_in_followup_window_is_deterministically_skipped(
    tmp_path: Path,
) -> None:
    main = MainProvider(reply="合成回复")
    planner = PlannerProvider(action="reply")
    rt = _make_runtime(tmp_path, main=main, planner=planner)

    # 1. Establish the bot <-> synthetic user A follow-up window via an explicit @bot turn.
    seed = rt.handle_event(
        _event("mf-seed-1", f"@{BOT_NICK} 帮我看看今晚安排", mentioned=True)
    )
    assert seed.reason == "agent_replied"
    main_calls_before = len(main.calls)
    planner_calls_before = len(planner.calls)
    outbound_before = _outbound_count(rt.db)

    # 2. Same sender now explicitly @s synthetic member B only (not @bot, no quote, no command).
    skipped = rt.handle_event(
        _event(
            "mf-other-1",
            "@合成成员乙 你帮我看看今晚安排",
            mentioned=False,
            mentioned_user_ids=("u_synth_b",),
        )
    )
    assert skipped.ambient_only is True
    assert skipped.reply_text == ""
    assert skipped.reason == "group_other_member_mention_skipped"
    assert len(main.calls) == main_calls_before
    assert len(planner.calls) == planner_calls_before
    assert _outbound_count(rt.db) == outbound_before
    rt.db.close()


def test_other_member_mention_gate_preserves_explicit_bot_quote_and_normal_followup(
    tmp_path: Path,
) -> None:
    main = MainProvider(reply="合成回复")
    planner = PlannerProvider(action="reply")
    rt = _make_runtime(tmp_path, main=main, planner=planner)

    seed = rt.handle_event(
        _event("mf-ctrl-seed", f"@{BOT_NICK} 帮我看下这个", mentioned=True)
    )
    assert seed.reason == "agent_replied"

    # 1. Simultaneously @bot and another synthetic member -> explicit bot path preserved.
    both = rt.handle_event(
        _event(
            "mf-ctrl-both",
            f"@{BOT_NICK} @合成成员乙 一起帮我看看",
            mentioned=True,
            mentioned_user_ids=("u_synth_b",),
        )
    )
    assert both.reason == "agent_replied"
    assert both.outbound_ids
    assert len(planner.calls) == 0
    main_after_both = len(main.calls)

    # 2. Quoting the bot while @ing another synthetic member -> quote-bot path preserved.
    quoted = rt.handle_event(
        _event(
            "mf-ctrl-quote",
            f"[引用 {BOT_NICK}：上一条回复] @合成成员乙 你也看下",
            mentioned=False,
            mentioned_user_ids=("u_synth_b",),
        )
    )
    assert quoted.reason == "agent_replied"
    assert quoted.outbound_ids
    assert len(planner.calls) == 0
    assert len(main.calls) == main_after_both + 1

    # 3. Ordinary un-mentioned follow-up from the same user still follows the original planner path.
    normal = rt.handle_event(_event("mf-ctrl-normal", "那明天下午呢", mentioned=False))
    assert normal.reason == "agent_replied"
    assert len(planner.calls) == 1
    assert len(main.calls) == main_after_both + 2
    assert _outbound_count(rt.db) == 4
    rt.db.close()
