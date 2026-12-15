"""Contract tests for the synchronous Layer-0 Heartflow engine.

These tests deliberately use an injected clock and no real sleeps, so cadence
math, legacy parity, soft gating, and thread safety are deterministic.
"""

from __future__ import annotations

import math
import random
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Sequence, get_args

from wechat_agent.config import AgentConfig
from wechat_agent.core.heartflow import (
    Arrival,
    GroupSignals,
    HeartflowConfig,
    HeartflowEngine,
    HeartflowTrigger,
    mean_message_interval,
    predict_message_interval,
)
from wechat_agent.core.planner import PlannerTrigger
from wechat_agent.core.session import SessionRuntime
from wechat_agent.core.tools import ToolRegistry
from wechat_agent.storage.db import Database
from wechat_agent.tools.builtin import register_builtin_tools
from wechat_agent.types import InboundEvent, LLMResponse


class FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def mono(self) -> float:
        return self.now

    def wall(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def _engine(mode: str = "legacy", **kwargs: Any) -> tuple[HeartflowEngine, FakeClock]:
    clock = FakeClock()
    cfg = HeartflowConfig(mode=mode, **kwargs)  # type: ignore[arg-type]
    engine = HeartflowEngine(
        cfg,
        clock=clock.mono,
        wall_clock=clock.wall,
        rng=random.Random(7),
    )
    return engine, clock


def _arrival(
    text: str,
    *,
    sender: str = "u1",
    clock: FakeClock,
    **kwargs: Any,
) -> Arrival:
    return Arrival(
        at_mono=clock.now,
        at_wall=clock.now,
        sender_id=sender,
        text=text,
        **kwargs,
    )


def test_interval_helpers_match_maibot_semantics() -> None:
    assert mean_message_interval([10.0, 20.0, 40.0]) == 15.0
    assert mean_message_interval([10.0, 10.0, 20.0]) == 10.0
    assert mean_message_interval([10.0]) is None
    assert mean_message_interval([]) is None
    assert predict_message_interval(10.0, 20.0) == 15.0
    assert predict_message_interval(None, 20.0) == 20.0
    assert predict_message_interval(None, None) is None


def test_trigger_literals_stay_in_lockstep() -> None:
    assert set(get_args(HeartflowTrigger)) == set(get_args(PlannerTrigger))


def test_config_default_is_legacy_and_from_env_defaults_to_soft(monkeypatch) -> None:
    direct = AgentConfig()
    assert direct.heartflow_mode == "legacy"
    assert direct.heartflow_talk_value == 0.85
    assert direct.heartflow_view_floor == 0.20
    mapped = HeartflowConfig.from_agent_config(direct)
    assert mapped.mode == "legacy"
    assert mapped.talk_value == 0.85

    monkeypatch.delenv("AGENT_HEARTFLOW_MODE", raising=False)
    monkeypatch.delenv("AGENT_HEARTFLOW_TALK_VALUE", raising=False)
    monkeypatch.delenv("AGENT_HEARTFLOW_VIEW_FLOOR", raising=False)
    monkeypatch.delenv("AGENT_HEARTFLOW_SILENCE_WAKE", raising=False)
    from_env = AgentConfig.from_env(env_file=Path("/nonexistent/heartflow.env"))
    assert from_env.heartflow_mode == "soft"
    assert from_env.heartflow_talk_value == 0.85
    assert from_env.heartflow_view_floor == 0.20
    assert from_env.heartflow_silence_wake is False

    monkeypatch.setenv("AGENT_HEARTFLOW_MODE", "legacy")
    monkeypatch.setenv("AGENT_HEARTFLOW_TALK_VALUE", "2.5")
    clamped = AgentConfig.from_env(env_file=Path("/nonexistent/heartflow.env"))
    assert clamped.heartflow_mode == "legacy"
    assert clamped.heartflow_talk_value == 1.0


def test_legacy_ambient_probe_and_reply_reset() -> None:
    engine, clock = _engine(
        "legacy",
        ambient_probe_every_n=3,
        proactive_cooldown_s=0.0,
        in_dialog_window_s=0.0,
    )
    signals = GroupSignals(proactive_enabled=True)
    first = engine.observe("s1", _arrival("hello 1", clock=clock), signals)
    second = engine.observe("s1", _arrival("hello 2", clock=clock), signals)
    third = engine.observe("s1", _arrival("hello 3", clock=clock), signals)
    assert first.session_action == "ambient"
    assert second.session_action == "ambient"
    assert third.session_action == "planner"
    assert third.trigger == "ambient_bubble"
    assert third.facts.gate_open is True

    engine.mark_reply("s1", proactive=True)
    after = engine.observe("s1", _arrival("hello 4", clock=clock), signals)
    assert after.session_action == "ambient"


def test_legacy_repeater_threshold_wave_gap_and_cooldown() -> None:
    engine, clock = _engine(
        "legacy",
        repeater_min_senders=3,
        ambient_probe_every_n=12,
        proactive_cooldown_s=100.0,
        in_dialog_window_s=0.0,
    )
    signals = GroupSignals(chime_enabled=True, proactive_enabled=False)
    first = engine.observe("s2", _arrival("same", sender="u1", clock=clock), signals)
    second = engine.observe("s2", _arrival("same", sender="u2", clock=clock), signals)
    third = engine.observe("s2", _arrival("same", sender="u3", clock=clock), signals)
    fourth = engine.observe("s2", _arrival("same", sender="u4", clock=clock), signals)
    assert first.session_action == "ambient"
    assert second.session_action == "ambient"
    assert third.trigger == "group_repeater"
    assert fourth.session_action == "ambient"

    # A new wave is tracked independently once the repeat key changes.
    engine.mark_reply("s2", proactive=True)
    for sender in ("u1", "u2", "u3"):
        result = engine.observe(
            "s2", _arrival("other", sender=sender, clock=clock), signals
        )
    # Cooldown is still active, so threshold firing must not become a planner call.
    assert result.session_action == "ambient"

    clock.advance(100.0)
    for sender in ("u1", "u2", "u3"):
        result = engine.observe(
            "s2", _arrival("third", sender=sender, clock=clock), signals
        )
    assert result.trigger == "group_repeater"


def test_legacy_dialog_and_dismiss() -> None:
    engine, clock = _engine("legacy", in_dialog_window_s=45.0)
    active = engine.observe(
        "s3",
        _arrival("follow-up", clock=clock),
        GroupSignals(in_dialog=True),
    )
    assert active.trigger == "active_dialog"

    dismissed = engine.observe(
        "s3",
        _arrival("闭嘴", clock=clock),
        GroupSignals(in_dialog=False, dismiss_dialog=True),
    )
    assert dismissed.session_action == "ambient"


def test_legacy_stale_matches_old_fallthrough_order() -> None:
    engine, clock = _engine("legacy", in_dialog_window_s=0.0)

    plain = engine.observe(
        "s12", _arrival("old chatter", clock=clock), GroupSignals(is_stale=True)
    )
    assert plain.session_action == "ambient"
    assert plain.reason == "group_ambient_recorded"

    blind = engine.observe(
        "s12",
        _arrival("[图片]", clock=clock),
        GroupSignals(is_stale=True, is_blind_placeholder=True),
    )
    assert blind.session_action == "drop"
    assert blind.reason == "media_placeholder_without_image"

    alias = engine.observe(
        "s12",
        _arrival("bot name", clock=clock),
        GroupSignals(is_stale=True, alias_hit=True),
    )
    assert alias.session_action == "drop"
    assert alias.reason == "stale_backlog_skipped"


def test_soft_talk_value_zero_is_silent_and_one_is_eager() -> None:
    silent_engine, silent_clock = _engine(
        "soft",
        talk_value=0.0,
        proactive_cooldown_s=0.0,
        in_dialog_window_s=0.0,
        view_floor=0.20,
    )
    silent_signals = GroupSignals(proactive_enabled=True)
    decisions = [
        silent_engine.observe(
            "s4", _arrival(f"quiet {i}", clock=silent_clock), silent_signals
        )
        for i in range(5)
    ]
    assert all(d.session_action == "ambient" for d in decisions)
    assert decisions[-1].facts.view_probability == 0.0

    eager_engine, eager_clock = _engine(
        "soft",
        talk_value=1.0,
        proactive_cooldown_s=0.0,
        in_dialog_window_s=0.0,
        view_floor=0.20,
    )
    eager = eager_engine.observe(
        "s5", _arrival("lively", clock=eager_clock), silent_signals
    )
    assert eager.trigger == "ambient_bubble"
    assert eager.facts.view_probability >= 0.20


def test_soft_readiness_suppresses_immediate_proactive_reply() -> None:
    engine, clock = _engine(
        "soft",
        talk_value=1.0,
        proactive_cooldown_s=10.0,
        in_dialog_window_s=0.0,
        view_floor=0.20,
    )
    signals = GroupSignals(proactive_enabled=True)
    engine.mark_reply("s6", proactive=True)
    immediate = engine.observe("s6", _arrival("too soon", clock=clock), signals)
    assert immediate.session_action == "ambient"
    assert immediate.facts.proactive_readiness == 0.0

    clock.advance(10.0)
    ready = engine.observe("s6", _arrival("ready now", clock=clock), signals)
    assert ready.trigger == "ambient_bubble"
    assert ready.facts.proactive_readiness == 1.0


def test_soft_repeater_score_and_one_shot_per_wave() -> None:
    engine, clock = _engine(
        "soft",
        repeater_min_senders=3,
        proactive_cooldown_s=0.0,
        in_dialog_window_s=0.0,
    )
    signals = GroupSignals(chime_enabled=True, proactive_enabled=False)
    first = engine.observe("s7", _arrival("echo", sender="u1", clock=clock), signals)
    second = engine.observe("s7", _arrival("echo", sender="u2", clock=clock), signals)
    third = engine.observe("s7", _arrival("echo", sender="u3", clock=clock), signals)
    assert first.session_action == "ambient"
    assert second.trigger == "group_repeater"
    assert second.facts.repeater_score >= 0.55
    assert third.session_action == "ambient"


def test_debounce_legacy_formulas_and_soft_adaptive_window() -> None:
    legacy, clock = _engine(
        "legacy",
        burst_quiet_s=0.25,
        burst_max_wait_s=1.0,
        empty_mention_quiet_s=0.05,
    )
    empty_plan = legacy.plan_debounce(
        "s8",
        is_group=True,
        is_empty_mention=True,
        first_at=clock.now,
        last_at=clock.now,
    )
    assert empty_plan.quiet_s == 0.25
    assert empty_plan.max_wait_s == 1.0
    burst_plan = legacy.plan_debounce(
        "s8",
        is_group=True,
        is_empty_mention=False,
        first_at=clock.now,
        last_at=clock.now,
    )
    assert burst_plan.quiet_s == 0.25

    zero_quiet, zero_clock = _engine(
        "legacy",
        burst_quiet_s=0.0,
        burst_max_wait_s=1.0,
        empty_mention_quiet_s=0.05,
    )
    zero_plan = zero_quiet.plan_debounce(
        "s9",
        is_group=True,
        is_empty_mention=True,
        first_at=zero_clock.now,
        last_at=zero_clock.now,
    )
    assert zero_plan.quiet_s == 0.05
    assert zero_plan.max_wait_s == 1.0

    soft, soft_clock = _engine(
        "soft",
        quiet_min_s=0.6,
        quiet_max_s=2.0,
        burst_max_wait_s=4.0,
        batch_limit_max_s=8.0,
    )
    idle = soft.plan_debounce(
        "s10",
        is_group=True,
        is_empty_mention=False,
        first_at=soft_clock.now,
        last_at=soft_clock.now,
    )
    assert idle.quiet_s == 0.6
    for i in range(20):
        soft.note_arrival(
            "s10", _arrival(f"burst {i}", sender=f"u{i % 4}", clock=soft_clock)
        )
    busy = soft.plan_debounce(
        "s10",
        is_group=True,
        is_empty_mention=False,
        first_at=soft_clock.now,
        last_at=soft_clock.now,
    )
    assert busy.quiet_s > idle.quiet_s
    assert busy.quiet_s <= 2.0


def test_facts_render_never_contains_user_text_or_scope_ids() -> None:
    engine, clock = _engine("soft", talk_value=1.0)
    engine.observe(
        "group:secret-scope",
        _arrival("SECRET_USER_TEXT wxid_should_not_leak", clock=clock),
        GroupSignals(proactive_enabled=True),
    )
    rendered = engine.snapshot("group:secret-scope").render()
    assert "SECRET_USER_TEXT" not in rendered
    assert "wxid_should_not_leak" not in rendered
    assert "secret-scope" not in rendered
    assert "活跃度=" in rendered
    assert "查看意愿=" in rendered


def test_barrier_concurrent_observe_is_safe() -> None:
    engine, clock = _engine("legacy", max_arrivals=64)
    barrier = threading.Barrier(8)

    def worker(index: int) -> None:
        barrier.wait(timeout=5.0)
        for i in range(50):
            engine.observe(
                "s11",
                _arrival(f"m-{index}-{i}", sender=f"u{index}", clock=clock),
                GroupSignals(),
            )

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(worker, range(8)))

    facts = engine.snapshot("s11")
    assert math.isfinite(facts.message_rate_1m)
    assert 0.0 <= facts.activity_score <= 1.0
    assert 0.0 <= facts.view_probability <= 1.0
    assert len(engine._states["s11"].arrivals) <= 64  # bounded ring buffer


class _SeqProvider:
    def __init__(self, responses: Sequence[LLMResponse]) -> None:
        self._responses = list(responses)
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
        self.calls.append(
            {
                "instructions": instructions,
                "messages": list(messages),
                "tools": list(tools),
                "session_key": session_key,
            }
        )
        if self._responses:
            return self._responses.pop(0)
        return LLMResponse(content="ok")


def _make_runtime(
    tmp_path: Path,
    *,
    mode: str,
    planner_responses: Sequence[LLMResponse],
    reply_responses: Sequence[LLMResponse],
) -> tuple[SessionRuntime, _SeqProvider, _SeqProvider]:
    personas_dir = tmp_path / f"personas-{mode}"
    personas_dir.mkdir()
    (personas_dir / "assistant.md").write_text(
        "---\nname: 小助手\naliases: [助手]\n---\n你是测试助手。",
        encoding="utf-8",
    )
    cfg = AgentConfig(
        data_dir=tmp_path / f"data-{mode}",
        personas_dir=personas_dir,
        default_persona="assistant",
        admin_user_id="wxid_admin",
        group_cooldown_s=0.0,
        group_hourly_cap=0,
        output_dedup_window_s=0.0,
        group_prompt_dedup_window_s=0.0,
        burst_quiet_s=0.0,
        in_dialog_window_s=0.0,
        proactive_cooldown_s=0.0,
        heartflow_mode=mode,
        heartflow_talk_value=1.0,
    )
    db = Database(cfg.db_path)
    reply_provider = _SeqProvider(reply_responses)
    planner_provider = _SeqProvider(planner_responses)
    registry = ToolRegistry()
    register_builtin_tools(
        registry, personas_dir=personas_dir, default_persona="assistant"
    )
    runtime = SessionRuntime(
        config=cfg,
        db=db,
        provider=reply_provider,
        planner_provider=planner_provider,
        registry=registry,
    )
    runtime.sync_heartbeat(startup=False, self_nick="测试助手")
    runtime.set_group_enabled("g-heartflow@chatroom", True, display_name="节拍测试群")
    return runtime, reply_provider, planner_provider


def test_session_runtime_soft_injects_facts_into_left_brain(tmp_path: Path) -> None:
    runtime, reply_provider, planner_provider = _make_runtime(
        tmp_path,
        mode="soft",
        planner_responses=[LLMResponse(content='{"action":"reply","reason":"alias"}')],
        reply_responses=[LLMResponse(content="我在。")],
    )
    outcome = runtime.handle_event(
        InboundEvent(
            event_id="hf-soft-1",
            conversation_id="g-heartflow@chatroom",
            is_group=True,
            sender_id="u1",
            sender_name="Alice",
            text="助手在吗",
            mentioned=False,
        )
    )
    assert outcome.reason == "agent_replied"
    assert outcome.reply_text == "我在。"
    assert len(planner_provider.calls) == 1
    assert len(reply_provider.calls) == 1
    planner_payload = planner_provider.calls[0]["messages"][-1]["content"]
    assert "<heartflow_facts>" in planner_payload
    assert "活跃度=" in planner_payload
    assert "查看意愿=" in planner_payload
    runtime.db.close()


def test_session_runtime_legacy_payload_has_no_facts_block(tmp_path: Path) -> None:
    runtime, _, planner_provider = _make_runtime(
        tmp_path,
        mode="legacy",
        planner_responses=[LLMResponse(content='{"action":"reply","reason":"alias"}')],
        reply_responses=[LLMResponse(content="我在。")],
    )
    outcome = runtime.handle_event(
        InboundEvent(
            event_id="hf-legacy-1",
            conversation_id="g-heartflow@chatroom",
            is_group=True,
            sender_id="u1",
            sender_name="Alice",
            text="助手在吗",
            mentioned=False,
        )
    )
    assert outcome.reason == "agent_replied"
    assert len(planner_provider.calls) == 1
    planner_payload = planner_provider.calls[0]["messages"][-1]["content"]
    assert "<heartflow_facts>" not in planner_payload
    runtime.db.close()


def test_soft_dialog_momentum_is_scoped_per_sender() -> None:
    engine, clock = _engine("soft", dialog_half_life_s=60.0)
    scope = "group:g1@chatroom"
    engine.mark_reply(scope, proactive=False, sender_id="u_alice")

    clock.advance(5.0)
    # Alice still has strong dialog momentum -> active_dialog
    d_alice = engine.observe(
        scope,
        Arrival(at_mono=clock.mono(), at_wall=clock.wall(), sender_id="u_alice", text="那后来呢"),
        GroupSignals(),
    )
    assert d_alice.session_action == "planner"
    assert d_alice.trigger == "active_dialog"
    assert d_alice.facts.dialog_momentum >= 0.35

    # Unrelated speaker Bob 1s later MUST NOT inherit Alice's dialog momentum
    clock.advance(1.0)
    d_bob = engine.observe(
        scope,
        Arrival(at_mono=clock.mono(), at_wall=clock.wall(), sender_id="u_bob", text="晚饭吃啥"),
        GroupSignals(),
    )
    assert d_bob.session_action == "ambient"
    assert d_bob.trigger is None
    assert d_bob.facts.dialog_momentum == 0.0


def test_soft_empty_mention_preserves_empty_mention_wait_floor() -> None:
    engine, clock = _engine(
        "soft",
        quiet_min_s=0.6,
        quiet_max_s=1.8,
        empty_mention_quiet_s=2.5,
        burst_max_wait_s=4.0,
    )
    plan = engine.plan_debounce(
        "group:g1@chatroom",
        is_group=True,
        is_empty_mention=True,
        first_at=clock.mono(),
        last_at=clock.mono(),
        same_author=True,
    )
    assert plan.quiet_s >= 2.5
    assert plan.max_wait_s >= plan.quiet_s


def test_decorated_group_nickname_mention_strip_and_quote_match(tmp_path: Path) -> None:
    from wechat_agent.core.session import _matches_bot_display_name

    runtime, _, planner_provider = _make_runtime(
        tmp_path,
        mode="soft",
        planner_responses=[LLMResponse(content='{"action":"skip","reason":"already_answered"}')],
        reply_responses=[],
    )
    runtime.sync_heartbeat(startup=False, self_nick="星际派蒙")
    assert runtime._strip_mention("@星际派蒙（升级中）") == ""
    assert runtime._strip_mention("@星际派蒙（升级中）\u2005") == ""
    assert runtime._strip_mention("@星际派蒙（升级中）\u2005 帮我看看 @小张\u2005 发的图") == "帮我看看 @小张\u2005 发的图"
    assert _matches_bot_display_name("星际派蒙（升级中）", {"星际派蒙"}) is True
    assert _matches_bot_display_name("星际派蒙(维护中)", {"星际派蒙"}) is True
    assert _matches_bot_display_name("小张", {"星际派蒙"}) is False

    # Bare decorated @ mention must enter empty_mention Left-Brain gate, NOT reply to "（升级中）"
    outcome = runtime.handle_event(
        InboundEvent(
            event_id="dec-at-1",
            conversation_id="g-heartflow@chatroom",
            is_group=True,
            sender_id="u1",
            sender_name="Alice",
            text="@星际派蒙（升级中）",
            mentioned=True,
        )
    )
    assert outcome.ambient_only is True
    assert len(planner_provider.calls) == 1
    assert "触发信号：empty_mention" in planner_provider.calls[0]["messages"][-1]["content"]
    runtime.db.close()


def test_dialog_half_life_matches_in_dialog_window_s() -> None:
    cfg = HeartflowConfig.from_agent_config(
        AgentConfig(heartflow_mode="soft", in_dialog_window_s=60.0)
    )
    clock = FakeClock()
    engine = HeartflowEngine(cfg, clock=clock.mono, wall_clock=clock.wall)
    scope = "group:g1@chatroom"
    engine.mark_reply(scope, proactive=False, sender_id="u1")

    clock.advance(55.0)
    d_in = engine.observe(
        scope,
        Arrival(at_mono=clock.mono(), at_wall=clock.wall(), sender_id="u1", text="继续问"),
        GroupSignals(),
    )
    assert d_in.trigger == "active_dialog"

    clock.advance(10.0)  # total 65s > 60s window
    d_out = engine.observe(
        scope,
        Arrival(at_mono=clock.mono(), at_wall=clock.wall(), sender_id="u1", text="问个其他事"),
        GroupSignals(),
    )
    assert d_out.trigger is None
    assert d_out.facts.dialog_momentum < 0.35


def test_ambient_bubble_text_reply_refreshes_sender_dialog_momentum(tmp_path: Path) -> None:
    """Reproduces the 10:54->10:55 missed-followup bug: an ambient_bubble text reply
    must refresh dialog_momentum for the addressed sender so their immediate followup
    enters active_dialog instead of being silently dropped by proactive_cooldown."""
    clock = FakeClock()
    cfg = HeartflowConfig(
        mode="soft",
        in_dialog_window_s=60.0,
        dialog_half_life_s=40.0,
        proactive_cooldown_s=60.0,
        talk_value=0.70,
        view_floor=0.25,
    )
    engine = HeartflowEngine(cfg, clock=clock.mono, wall_clock=clock.wall)
    scope = "group:g1@chatroom"

    # Bot replies via ambient_bubble with refresh_dialog=True
    engine.mark_reply(scope, proactive=True, sender_id="u_alice", refresh_dialog=True)
    clock.advance(13.0)

    # Same speaker follows up 13s later while proactive_cooldown is still active
    d_alice = engine.observe(
        scope,
        Arrival(at_mono=clock.mono(), at_wall=clock.wall(), sender_id="u_alice", text="那你帮我写个小游戏"),
        GroupSignals(proactive_enabled=True),
    )
    assert d_alice.session_action == "planner"
    assert d_alice.trigger == "active_dialog"
    assert d_alice.facts.dialog_momentum >= 0.35

    # Another speaker does NOT inherit u_alice's dialog momentum and stays gated by proactive cooldown
    d_bob = engine.observe(
        scope,
        Arrival(at_mono=clock.mono(), at_wall=clock.wall(), sender_id="u_bob", text="中午吃啥"),
        GroupSignals(proactive_enabled=True),
    )
    assert d_bob.trigger != "active_dialog"


def test_recover_orphaned_pending_tasks_and_inflight_drain(tmp_path: Path) -> None:
    import time

    runtime, _reply_prov, _planner_prov = _make_runtime(
        tmp_path,
        mode="soft",
        reply_responses=[LLMResponse(content="收到，重启补回！")],
        planner_responses=[],
    )
    now = time.time()
    # Insert 3 orphaned pending tasks:
    # 1) fresh explicit @ mention -> MUST be recovered & replayed
    # 2) fresh non-explicit ambient -> MUST be dropped, not replayed
    # 3) ancient explicit @ mention (> 60s) -> MUST be dropped as stale
    with runtime.db.transaction() as conn:
        conn.execute(
            """
            INSERT INTO inbox_tasks (task_id, event_id, scope_id, payload_json, status, created_at, updated_at)
            VALUES (?, ?, ?, ?, 'pending', ?, ?)
            """,
            (
                "task-fresh-explicit",
                "ev-fresh-1",
                "group:g-heartflow@chatroom",
                '{"text":"帮我算个账","sender_id":"u1","sender_name":"Alice","explicit":true,"allow_semantic_skip":false,"is_special":false}',
                now - 5.0,
                now - 5.0,
            ),
        )
        conn.execute(
            """
            INSERT INTO inbox_tasks (task_id, event_id, scope_id, payload_json, status, created_at, updated_at)
            VALUES (?, ?, ?, ?, 'pending', ?, ?)
            """,
            (
                "task-fresh-ambient",
                "ev-fresh-2",
                "group:g-heartflow@chatroom",
                '{"text":"随便聊聊","sender_id":"u2","sender_name":"Bob","explicit":false,"allow_semantic_skip":true,"is_special":false}',
                now - 5.0,
                now - 5.0,
            ),
        )
        conn.execute(
            """
            INSERT INTO inbox_tasks (task_id, event_id, scope_id, payload_json, status, created_at, updated_at)
            VALUES (?, ?, ?, ?, 'pending', ?, ?)
            """,
            (
                "task-old-explicit",
                "ev-old-1",
                "group:g-heartflow@chatroom",
                '{"text":"很久之前的消息","sender_id":"u1","sender_name":"Alice","explicit":true,"allow_semantic_skip":false,"is_special":false}',
                now - 300.0,
                now - 300.0,
            ),
        )

    replays = runtime.recover_orphaned_tasks(max_age_s=60.0)
    assert len(replays) == 1
    assert replays[0].text == "帮我算个账"
    assert replays[0].mentioned is True
    assert replays[0].conversation_id == "g-heartflow@chatroom"

    # Second call returns nothing (idempotent, never double-replays)
    assert runtime.recover_orphaned_tasks(max_age_s=60.0) == []

    # Executing the recovered event produces a real reply
    out = runtime.handle_event(replays[0])
    assert out.accepted is True
    assert out.reply_text == "收到，重启补回！"
    assert runtime.wait_for_inflight(timeout_s=2.0) is True
    runtime.db.close()


def test_only_other_member_mention_signal_skips_followup_window_in_legacy_and_soft() -> None:
    for mode in ("legacy", "soft"):
        engine, clock = _engine(
            mode,
            in_dialog_window_s=60.0,
            dialog_half_life_s=60.0,
        )
        scope = f"group:synth-group-27-{mode}"
        engine.mark_reply(scope, proactive=False, sender_id="u_synth_a")
        clock.advance(5.0)

        # Only @ another member during the follow-up window -> deterministic drop, no planner.
        dropped = engine.observe(
            scope,
            _arrival(
                "@合成成员乙 你晚上有空吗",
                sender="u_synth_a",
                clock=clock,
            ),
            GroupSignals(in_dialog=True, mentions_other_only=True),
        )
        assert dropped.session_action == "drop"
        assert dropped.trigger is None
        assert dropped.reason == "group_other_member_mention_skipped"

        # Ordinary follow-up (no other-member-only mention) keeps active_dialog -> planner.
        normal = engine.observe(
            scope,
            _arrival("那明天下午呢", sender="u_synth_a", clock=clock),
            GroupSignals(in_dialog=True),
        )
        assert normal.session_action == "planner"
        assert normal.trigger == "active_dialog"


def test_only_other_member_mention_gate_is_limited_to_followup_window() -> None:
    for mode in ("legacy", "soft"):
        engine, clock = _engine(
            mode,
            in_dialog_window_s=60.0,
            dialog_half_life_s=60.0,
        )
        scope = f"group:synth-group-27-scope-{mode}"
        # No prior bot reply -> outside the follow-up window. Free-reply semantics must stay intact.
        decision = engine.observe(
            scope,
            _arrival("@合成成员乙 今晚有空吗", sender="u_synth_a", clock=clock),
            GroupSignals(free_reply=True, mentions_other_only=True),
        )
        assert decision.session_action == "planner"
        assert decision.trigger == "free_reply"
