"""MaiBot-inspired synchronous Layer-0 Heartflow.

This module is intentionally pure: no DB, no LLM, no network, no asyncio.
It owns per-scope cadence state and debounce math only.  `SessionRuntime` is
responsible for I/O, persistence, and the `_scope_lock` around a turn.

Two behavior profiles exist:

* ``legacy`` reproduces the pre-Heartflow hard gates exactly, so existing
  tests and production configs keep their current behavior.
* ``soft`` turns the old hard cutoffs into 0..1 cadence facts (activity,
  dialog momentum, proactive readiness, repeater score) and lets the
  Left-Brain planner decide with those facts in front of it.

``shadow`` computes facts but keeps the legacy decision path.
"""

from __future__ import annotations

import math
import random
import re
import threading
import time
from collections import Counter, deque
from dataclasses import dataclass, field, replace
from typing import Callable, Literal, Sequence

HeartflowMode = Literal["legacy", "shadow", "soft"]

# Keep these literals in lockstep with `wechat_agent.core.planner.PlannerTrigger`.
# `tests/test_heartflow_engine.py` asserts the two sets are identical.
HeartflowTrigger = Literal[
    "alias_hit",
    "active_dialog",
    "group_repeater",
    "ambient_bubble",
    "free_reply",
    "empty_mention",
    "queued_followup",
    "silence_wake",
]

_EPS = 1e-9
_EMOJI_ONLY_RE = re.compile(
    r"^[\s\U0001F000-\U0001FAFF☀-➿️‍⃣]+$"
)


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, float(value)))


def mean_message_interval(received_times: Sequence[float]) -> float | None:
    """MaiBot-style mean interval over unique arrival timestamps."""
    times = sorted({float(t) for t in received_times if float(t) > 0})
    if len(times) < 2:
        return None
    return (times[-1] - times[0]) / (len(times) - 1)


def predict_message_interval(
    current: float | None, previous: float | None
) -> float | None:
    """Average the current and previous context interval when both exist."""
    intervals = [float(v) for v in (current, previous) if v is not None and v >= 0]
    return sum(intervals) / len(intervals) if intervals else None


def is_pure_emoji_text(text: str) -> bool:
    s = (text or "").strip()
    return bool(s) and bool(_EMOJI_ONLY_RE.fullmatch(s))


def _normalize_repeat_key(text: str) -> str:
    return re.sub(r"\s+", "", (text or "").strip()).lower()


@dataclass(frozen=True)
class HeartflowConfig:
    """All Layer-0 timing knobs.  Legacy fields mirror `AgentConfig` 1:1."""

    mode: HeartflowMode = "legacy"
    # Master MaiBot-style talk value.  soft: base_view_prob = talk_value ** 2.
    talk_value: float = 0.85
    view_floor: float = 0.20
    silence_wake: bool = False

    # Legacy-compatible knobs.
    in_dialog_window_s: float = 45.0
    proactive_cooldown_s: float = 150.0
    repeater_min_senders: int = 3
    ambient_probe_every_n: int = 12
    repeater_wave_gap_s: float = 300.0
    burst_quiet_s: float = 0.0
    burst_max_wait_s: float = 4.0
    empty_mention_quiet_s: float = 2.5

    # Soft cadence knobs.
    cadence_window_s: float = 60.0
    dialog_half_life_s: float = 45.0
    activity_scale_per_min: float = 6.0
    quiet_min_s: float = 0.6
    quiet_max_s: float = 2.0
    batch_limit_max_s: float = 8.0
    max_arrivals: int = 120
    seed: int | None = None

    @classmethod
    def from_agent_config(cls, cfg: object) -> "HeartflowConfig":
        """Map a frozen `AgentConfig` (or a test double) without importing it."""

        mode_raw = str(getattr(cfg, "heartflow_mode", "legacy") or "legacy").strip().lower()
        mode: HeartflowMode = (
            mode_raw if mode_raw in ("legacy", "shadow", "soft") else "legacy"
        )
        in_dialog = float(getattr(cfg, "in_dialog_window_s", 45.0))
        return cls(
            mode=mode,
            talk_value=clamp(float(getattr(cfg, "heartflow_talk_value", 0.85))),
            view_floor=clamp(float(getattr(cfg, "heartflow_view_floor", 0.20))),
            silence_wake=bool(getattr(cfg, "heartflow_silence_wake", False)),
            in_dialog_window_s=in_dialog,
            proactive_cooldown_s=float(getattr(cfg, "proactive_cooldown_s", 150.0)),
            repeater_min_senders=max(
                2, int(getattr(cfg, "repeater_min_senders", 3))
            ),
            ambient_probe_every_n=max(
                1, int(getattr(cfg, "ambient_probe_every_n", 12))
            ),
            burst_quiet_s=float(getattr(cfg, "burst_quiet_s", 0.0)),
            burst_max_wait_s=float(getattr(cfg, "burst_max_wait_s", 4.0)),
            empty_mention_quiet_s=float(
                getattr(cfg, "empty_mention_quiet_s", 2.5)
            ),
            dialog_half_life_s=(
                0.0 if in_dialog <= 0 else max(1.0, in_dialog / (math.log(1.0 / 0.35) / math.log(2.0)))
            ),
        )


@dataclass(frozen=True)
class Arrival:
    at_mono: float
    at_wall: float
    sender_id: str
    text: str
    is_mention: bool = False
    is_quote_bot: bool = False
    is_command: bool = False
    is_media: bool = False
    is_bare_image: bool = False
    is_pure_emoji: bool = False
    has_url: bool = False


@dataclass(frozen=True)
class GroupSignals:
    chime_enabled: bool = False
    free_reply: bool = False
    proactive_enabled: bool = False
    alias_hit: bool = False
    in_dialog: bool = False
    dismiss_dialog: bool = False
    is_stale: bool = False
    has_auto_url: bool = False
    is_blind_placeholder: bool = False
    # True when the non-explicit message explicitly @s other member(s) but not the bot.
    mentions_other_only: bool = False


@dataclass(frozen=True)
class CadenceFacts:
    """Objective platform statistics passed to the Left-Brain.

    `render()` must only emit numbers and fixed labels.  Never put user text,
    nicknames, group names, or raw chat content in this object's rendering.
    """

    scope_id: str
    batch_size: int = 1
    batch_span_s: float = 0.0
    new_batch: bool = True
    same_author_followup: bool = False

    message_rate_1m: float = 0.0
    mean_interval_s: float | None = None
    predicted_interval_s: float | None = None
    quiet_for_s: float = 0.0
    active_senders_1m: int = 0
    sender_entropy: float = 0.0
    activity_score: float = 0.0
    burstiness: float = 0.0

    dialog_momentum: float = 0.0
    seconds_since_bot_reply: float | None = None
    after_bot_reply: bool = False

    seconds_since_last_proactive: float | None = None
    proactive_readiness: float = 0.0

    repeater_score: float = 0.0
    repeater_senders: int = 0
    repeater_similarity: float = 0.0

    view_probability: float = 0.0
    gate_open: bool = False

    def render(self) -> str:
        mean = (
            "未知"
            if self.mean_interval_s is None
            else f"{self.mean_interval_s:.2f}s"
        )
        pred = (
            "未知"
            if self.predicted_interval_s is None
            else f"{self.predicted_interval_s:.2f}s"
        )
        since_bot = (
            "无"
            if self.seconds_since_bot_reply is None
            else f"{self.seconds_since_bot_reply:.1f}s"
        )
        since_proactive = (
            "无"
            if self.seconds_since_last_proactive is None
            else f"{self.seconds_since_last_proactive:.1f}s"
        )
        return "\n".join(
            (
                f"活跃度={self.activity_score:.2f}/1.00 消息频率={self.message_rate_1m:.2f}/分 "
                f"平均间隔={mean} 预测间隔={pred} 静默={self.quiet_for_s:.1f}s "
                f"近1分钟={self.active_senders_1m}人 波动={self.burstiness:.2f}",
                f"对话惯性={self.dialog_momentum:.2f} 距上次机器人={since_bot} "
                f"距上次主动={since_proactive} 主动就绪={self.proactive_readiness:.2f}",
                f"复读={self.repeater_score:.2f}（{self.repeater_senders}人/相似"
                f"{self.repeater_similarity:.2f}） 查看意愿={self.view_probability:.2f} "
                f"本批={self.batch_size}条/{self.batch_span_s:.1f}s",
            )
        )


@dataclass(frozen=True)
class DebouncePlan:
    quiet_s: float
    max_wait_s: float
    deadline_mono: float
    cap_mono: float
    reason: str


@dataclass(frozen=True)
class HeartflowDecision:
    session_action: Literal["direct", "planner", "ambient", "drop"]
    trigger: HeartflowTrigger | None
    facts: CadenceFacts
    gate_open: bool
    reason: str
    debounce: DebouncePlan | None = None


@dataclass
class _ScopeState:
    arrivals: deque[Arrival]
    last_arrival_mono: float | None = None
    last_author: str = ""
    last_bot_reply_mono: float | None = None
    last_proactive_mono: float | None = None
    last_planner_mono: float | None = None
    dialog_mark_mono: float | None = None
    dialog_marks_by_sender: dict[str, float] = field(default_factory=dict)
    ambient_counter: int = 0

    repeater_key: str = ""
    repeater_raw: str = ""
    repeater_senders: set[str] = field(default_factory=set)
    repeater_first_mono: float = 0.0
    repeater_last_mono: float = 0.0
    repeater_last_wall: float = 0.0
    repeater_similarity: float = 0.0
    repeater_triggered: bool = False
    soft_repeater_triggered: bool = False

    current_interval: float | None = None
    previous_interval: float | None = None

    silence_generation: int = 0
    silence_handled_generation: int = 0
    rng: random.Random = field(default_factory=random.Random)


class HeartflowEngine:
    """Thread-safe, synchronous Layer-0 state machine.

    Lock contract:
    * `_lock` protects only in-memory cadence state.
    * No DB/LLM/IO/`Condition.wait` is allowed while holding `_lock`.
    * `_lock` is a leaf lock: callers may hold a session condition or
      `_scope_lock` while calling a short engine method, but the engine must
      never acquire a session lock or wait.  The mandated order is
      `_scope_lock -> _lock`.
    """

    def __init__(
        self,
        cfg: HeartflowConfig,
        *,
        clock: Callable[[], float] = time.monotonic,
        wall_clock: Callable[[], float] = time.time,
        rng: random.Random | None = None,
    ) -> None:
        self.config = cfg
        self._clock = clock
        self._wall_clock = wall_clock
        self._rng = rng
        self._lock = threading.RLock()
        self._states: dict[str, _ScopeState] = {}

    @property
    def mode(self) -> HeartflowMode:
        return self.config.mode

    # ------------------------------------------------------------------ state
    def _state(self, scope_id: str) -> _ScopeState:
        state = self._states.get(scope_id)
        if state is None:
            if self.config.seed is not None:
                rng = random.Random(f"{self.config.seed}:{scope_id}")
            else:
                rng = self._rng or random.Random()
            state = _ScopeState(
                arrivals=deque(maxlen=max(8, int(self.config.max_arrivals))),
                rng=rng,
            )
            self._states[scope_id] = state
        return state

    def _record_locked(self, state: _ScopeState, arrival: Arrival, now: float) -> None:
        at = arrival.at_mono if arrival.at_mono > 0 else now
        state.arrivals.append(
            replace(arrival, at_mono=at) if at != arrival.at_mono else arrival
        )
        state.last_arrival_mono = at
        state.last_author = arrival.sender_id

    def _update_repeater_locked(
        self,
        state: _ScopeState,
        arrival: Arrival,
        *,
        chime_enabled: bool,
        is_blind_placeholder: bool,
        now_mono: float,
    ) -> bool:
        text = (arrival.text or "").strip()
        eligible = (
            not arrival.is_media
            and 1 <= len(text) <= 80
            and not text.startswith("/")
            and not is_blind_placeholder
            and not arrival.has_url
        )
        if not eligible or not text:
            state.repeater_key = ""
            state.repeater_raw = ""
            state.repeater_senders.clear()
            state.repeater_similarity = 0.0
            state.repeater_triggered = False
            state.soft_repeater_triggered = False
            return False

        key = _normalize_repeat_key(text)
        if not key:
            state.repeater_key = ""
            state.repeater_raw = ""
            state.repeater_senders.clear()
            state.repeater_similarity = 0.0
            state.repeater_triggered = False
            state.soft_repeater_triggered = False
            return False

        gap = max(1.0, float(self.config.repeater_wave_gap_s))
        if (
            state.repeater_key == key
            and (now_mono - state.repeater_last_mono) <= gap
        ):
            state.repeater_senders.add(arrival.sender_id)
            state.repeater_last_mono = now_mono
            state.repeater_last_wall = arrival.at_wall or self._wall_clock()
            state.repeater_similarity = 1.0
            if (
                chime_enabled
                and not state.repeater_triggered
                and len(state.repeater_senders)
                >= max(2, int(self.config.repeater_min_senders))
            ):
                state.repeater_triggered = True
                return True
            return False

        state.repeater_key = key
        state.repeater_raw = text
        state.repeater_senders = {arrival.sender_id}
        state.repeater_first_mono = now_mono
        state.repeater_last_mono = now_mono
        state.repeater_last_wall = arrival.at_wall or self._wall_clock()
        state.repeater_similarity = 1.0
        state.repeater_triggered = False
        state.soft_repeater_triggered = False
        return False

    # ------------------------------------------------------------------ facts
    def _facts_locked(
        self,
        scope_id: str,
        state: _ScopeState,
        now: float,
        *,
        sender_id: str = "",
    ) -> CadenceFacts:
        window = max(0.0, float(self.config.cadence_window_s))
        if window > 0:
            recent = [
                a
                for a in state.arrivals
                if (a.at_mono if a.at_mono > 0 else now) >= now - window
            ]
        else:
            recent = list(state.arrivals)

        times = [a.at_mono for a in recent if a.at_mono > 0]
        mean_interval = mean_message_interval(times)
        predicted = predict_message_interval(
            mean_interval, state.previous_interval
        )
        rate = (len(recent) / window * 60.0) if window > 0 else 0.0

        sender_counts = Counter(
            a.sender_id for a in recent if a.sender_id
        )
        active_senders = len(sender_counts)
        if active_senders <= 1:
            entropy = 0.0
        else:
            total = sum(sender_counts.values())
            entropy = -sum(
                (count / total) * math.log(count / total)
                for count in sender_counts.values()
            ) / math.log(active_senders + 1)
            entropy = clamp(entropy)

        activity = clamp(
            1.0
            - math.exp(
                -rate / max(0.1, float(self.config.activity_scale_per_min))
            )
        )

        burstiness = 0.0
        if len(times) >= 2:
            ordered = sorted(times)
            intervals = [
                b - a for a, b in zip(ordered, ordered[1:]) if b >= a
            ]
            if intervals:
                avg = sum(intervals) / len(intervals)
                if avg > _EPS:
                    var = sum((x - avg) ** 2 for x in intervals) / len(intervals)
                    cv = math.sqrt(var) / avg
                    burstiness = clamp(cv / (cv + 1.0))

        quiet_for = (
            max(0.0, now - state.last_arrival_mono)
            if state.last_arrival_mono is not None
            else 0.0
        )

        half_life = max(0.0, float(self.config.dialog_half_life_s))
        if sender_id:
            sender_mark = state.dialog_marks_by_sender.get(sender_id)
            if sender_mark is None and not state.dialog_marks_by_sender:
                sender_mark = state.dialog_mark_mono
        else:
            sender_mark = state.dialog_mark_mono
        if sender_mark is None or half_life <= 0:
            dialog = 0.0
        else:
            elapsed = max(0.0, now - sender_mark)
            dialog = clamp(math.exp(-math.log(2.0) * elapsed / half_life))

        seconds_since_bot = (
            max(0.0, now - state.last_bot_reply_mono)
            if state.last_bot_reply_mono is not None
            else None
        )
        after_bot = bool(
            seconds_since_bot is not None
            and half_life > 0
            and seconds_since_bot <= 2.0 * half_life
        )

        cooldown = max(0.0, float(self.config.proactive_cooldown_s))
        if state.last_proactive_mono is None or cooldown <= 0:
            since_proactive = (
                None
                if state.last_proactive_mono is None
                else max(0.0, now - state.last_proactive_mono)
            )
            readiness = 1.0
        else:
            since_proactive = max(0.0, now - state.last_proactive_mono)
            readiness = clamp(since_proactive / cooldown)

        sender_floor = max(2, int(self.config.repeater_min_senders))
        if state.repeater_key and state.repeater_senders:
            elapsed = max(0.0, now - state.repeater_last_mono)
            gap = max(1.0, float(self.config.repeater_wave_gap_s))
            recency = clamp(math.exp(-math.log(2.0) * elapsed / gap))
            sender_factor = clamp(len(state.repeater_senders) / sender_floor)
            similarity = clamp(state.repeater_similarity)
            repeater_score = clamp(
                sender_factor * recency * (0.6 + 0.4 * similarity)
            )
            repeater_senders = len(state.repeater_senders)
        else:
            repeater_score = 0.0
            repeater_senders = 0
            similarity = 0.0

        base_view = clamp(float(self.config.talk_value)) ** 2
        view_probability = clamp(base_view * (0.6 + 0.4 * activity))

        return CadenceFacts(
            scope_id=scope_id,
            message_rate_1m=rate,
            mean_interval_s=mean_interval,
            predicted_interval_s=predicted,
            quiet_for_s=quiet_for,
            active_senders_1m=active_senders,
            sender_entropy=entropy,
            activity_score=activity,
            burstiness=burstiness,
            dialog_momentum=dialog,
            seconds_since_bot_reply=seconds_since_bot,
            after_bot_reply=after_bot,
            seconds_since_last_proactive=since_proactive,
            proactive_readiness=readiness,
            repeater_score=repeater_score,
            repeater_senders=repeater_senders,
            repeater_similarity=similarity,
            view_probability=view_probability,
        )

    # --------------------------------------------------------------- observe
    def observe(
        self,
        scope_id: str,
        arrival: Arrival,
        signals: GroupSignals,
    ) -> HeartflowDecision:
        now = self._clock()
        with self._lock:
            state = self._state(scope_id)
            self._record_locked(state, arrival, now)
            repeater_fired = False
            if not signals.is_stale:
                repeater_fired = self._update_repeater_locked(
                    state,
                    arrival,
                    chime_enabled=signals.chime_enabled,
                    is_blind_placeholder=signals.is_blind_placeholder,
                    now_mono=now,
                )
            facts = self._facts_locked(
                scope_id, state, now, sender_id=arrival.sender_id
            )
            if self.config.mode == "soft":
                return self._observe_soft_locked(
                    state,
                    facts,
                    signals,
                    repeater_fired,
                    now,
                    sender_id=arrival.sender_id,
                )
            return self._observe_legacy_locked(
                state, facts, signals, repeater_fired, now
            )

    def _cooldown_ok(self, state: _ScopeState, now: float) -> bool:
        cooldown = max(0.0, float(self.config.proactive_cooldown_s))
        if cooldown <= 0 or state.last_proactive_mono is None:
            return True
        return (now - state.last_proactive_mono) >= cooldown

    def _observe_legacy_locked(
        self,
        state: _ScopeState,
        facts: CadenceFacts,
        signals: GroupSignals,
        repeater_fired: bool,
        now: float,
    ) -> HeartflowDecision:
        # Legacy checked blind placeholders before the final stale guard; keep
        # that exact ordering so a stale blind event keeps its old drop reason.
        if signals.is_blind_placeholder:
            return HeartflowDecision(
                "drop", None, facts, False, "media_placeholder_without_image"
            )
        if signals.is_stale:
            # Old flow only reached its final stale guard when a trigger had
            # already matched (alias/dialog/free_reply/auto_url); a plain stale
            # non-explicit message fell through to the ambient path instead.
            if (
                signals.has_auto_url
                or signals.alias_hit
                or signals.in_dialog
                or signals.free_reply
            ):
                return HeartflowDecision(
                    "drop", None, facts, False, "stale_backlog_skipped"
                )
            return HeartflowDecision(
                "ambient", None, facts, False, "group_ambient_recorded"
            )
        if signals.mentions_other_only and signals.in_dialog:
            return HeartflowDecision(
                "drop", None, facts, False, "group_other_member_mention_skipped"
            )
        if repeater_fired and self._cooldown_ok(state, now):
            return self._planner("group_repeater", facts, "legacy_repeater")
        if signals.has_auto_url:
            return HeartflowDecision("direct", None, facts, False, "auto_url")
        if signals.alias_hit:
            return self._planner("alias_hit", facts, "legacy_alias")
        if signals.in_dialog:
            return self._planner("active_dialog", facts, "legacy_dialog")
        if signals.free_reply:
            return self._planner("free_reply", facts, "legacy_free_reply")
        if signals.proactive_enabled and self._cooldown_ok(state, now):
            state.ambient_counter += 1
            if state.ambient_counter >= max(
                1, int(self.config.ambient_probe_every_n)
            ):
                state.ambient_counter = 0
                return self._planner(
                    "ambient_bubble", facts, "legacy_ambient_probe"
                )
        return HeartflowDecision(
            "ambient", None, facts, False, "group_ambient_recorded"
        )

    def _observe_soft_locked(
        self,
        state: _ScopeState,
        facts: CadenceFacts,
        signals: GroupSignals,
        repeater_fired: bool,
        now: float,
        *,
        sender_id: str = "",
    ) -> HeartflowDecision:
        if signals.is_stale:
            return HeartflowDecision(
                "drop", None, facts, False, "stale_backlog_skipped"
            )
        if signals.dismiss_dialog:
            if sender_id:
                state.dialog_marks_by_sender.pop(sender_id, None)
                state.dialog_mark_mono = (
                    max(state.dialog_marks_by_sender.values())
                    if state.dialog_marks_by_sender
                    else None
                )
            else:
                state.dialog_mark_mono = None
                state.dialog_marks_by_sender.clear()
            facts = replace(facts, dialog_momentum=0.0)
        if signals.mentions_other_only and (
            signals.in_dialog or facts.dialog_momentum >= 0.35
        ):
            return HeartflowDecision(
                "drop", None, facts, False, "group_other_member_mention_skipped"
            )
        if (
            signals.chime_enabled
            and facts.repeater_senders >= 2
            and facts.repeater_score >= 0.55
            and not state.soft_repeater_triggered
        ):
            state.soft_repeater_triggered = True
            return self._planner(
                "group_repeater",
                facts,
                f"soft_repeater_score={facts.repeater_score:.2f}",
            )
        if signals.is_blind_placeholder:
            return HeartflowDecision(
                "drop", None, facts, False, "media_placeholder_without_image"
            )
        if signals.has_auto_url:
            return HeartflowDecision("direct", None, facts, False, "auto_url")
        if signals.alias_hit:
            return self._planner("alias_hit", facts, "soft_alias")
        if facts.dialog_momentum >= 0.35:
            return self._planner(
                "active_dialog",
                facts,
                f"soft_dialog={facts.dialog_momentum:.2f}",
            )
        if signals.free_reply:
            return self._planner("free_reply", facts, "soft_free_reply")
        if signals.proactive_enabled:
            state.ambient_counter += 1
            ambient_gate = facts.view_probability * facts.proactive_readiness
            if ambient_gate >= self.config.view_floor and facts.view_probability > 0:
                state.ambient_counter = 0
                return self._planner(
                    "ambient_bubble",
                    facts,
                    f"soft_ambient_gate={ambient_gate:.2f}",
                )
        return HeartflowDecision(
            "ambient", None, facts, False, "group_ambient_recorded"
        )

    @staticmethod
    def _planner(
        trigger: HeartflowTrigger, facts: CadenceFacts, reason: str
    ) -> HeartflowDecision:
        return HeartflowDecision(
            "planner", trigger, replace(facts, gate_open=True), True, reason
        )

    # ------------------------------------------------------------- debounce
    def plan_debounce(
        self,
        scope_id: str,
        *,
        is_group: bool,
        is_empty_mention: bool,
        first_at: float,
        last_at: float,
        same_author: bool = True,
    ) -> DebouncePlan:
        with self._lock:
            state = self._state(scope_id)
            now = self._clock()
            facts = self._facts_locked(scope_id, state, now)

        if self.config.mode != "soft":
            if is_empty_mention:
                quiet_s = max(
                    0.05,
                    min(
                        float(self.config.burst_max_wait_s),
                        max(
                            float(self.config.burst_quiet_s),
                            float(self.config.empty_mention_quiet_s),
                        ),
                    ),
                )
            else:
                quiet_s = max(0.05, float(self.config.burst_quiet_s))
            max_wait_s = max(quiet_s, float(self.config.burst_max_wait_s))
            reason = "legacy_debounce"
        else:
            span = float(self.config.quiet_max_s - self.config.quiet_min_s)
            quiet_s = clamp(
                float(self.config.quiet_min_s)
                + facts.activity_score * max(0.0, span),
                float(self.config.quiet_min_s),
                float(self.config.quiet_max_s),
            )
            if not same_author:
                quiet_s = max(0.15, quiet_s * 0.6)
            if is_empty_mention:
                empty_floor = min(
                    max(0.05, float(self.config.burst_max_wait_s)),
                    max(0.05, float(self.config.empty_mention_quiet_s)),
                )
                quiet_s = max(quiet_s, empty_floor)
            max_wait_s = max(
                quiet_s,
                min(
                    float(self.config.batch_limit_max_s),
                    max(quiet_s, float(self.config.burst_max_wait_s)),
                ),
            )
            reason = (
                f"soft_debounce activity={facts.activity_score:.2f} "
                f"quiet={quiet_s:.2f}s"
            )

        return DebouncePlan(
            quiet_s=quiet_s,
            max_wait_s=max_wait_s,
            deadline_mono=float(last_at) + quiet_s,
            cap_mono=float(first_at) + max_wait_s,
            reason=reason,
        )

    # ------------------------------------------------------------- lifecycle
    def note_arrival(self, scope_id: str, arrival: Arrival) -> None:
        """Record a coalesced follower without triggering a decision."""
        now = self._clock()
        with self._lock:
            self._record_locked(self._state(scope_id), arrival, now)

    def note_direct(self, scope_id: str) -> None:
        """Explicit @ / quote / command: reset repeater wave and ambient probe."""
        with self._lock:
            state = self._state(scope_id)
            state.repeater_key = ""
            state.repeater_raw = ""
            state.repeater_senders.clear()
            state.repeater_similarity = 0.0
            state.repeater_triggered = False
            state.soft_repeater_triggered = False
            state.ambient_counter = 0

    def observe_repeater(
        self,
        *,
        scope_id: str,
        sender_id: str,
        text: str,
        chime_enabled: bool,
        has_media: bool,
        has_url: bool = False,
        is_blind_placeholder: bool = False,
        at_mono: float | None = None,
        at_wall: float | None = None,
    ) -> bool:
        """Compatibility entry point for the old `_track_group_repeater`."""
        now = self._clock() if at_mono is None else at_mono
        wall = self._wall_clock() if at_wall is None else at_wall
        arrival = Arrival(
            at_mono=now,
            at_wall=wall,
            sender_id=sender_id,
            text=text,
            is_media=has_media,
            has_url=has_url,
        )
        with self._lock:
            return self._update_repeater_locked(
                self._state(scope_id),
                arrival,
                chime_enabled=chime_enabled,
                is_blind_placeholder=is_blind_placeholder,
                now_mono=now,
            )

    def mark_reply(
        self,
        scope_id: str,
        *,
        proactive: bool,
        sender_id: str = "",
        refresh_dialog: bool | None = None,
    ) -> None:
        now = self._clock()
        should_refresh = (not proactive) if refresh_dialog is None else bool(refresh_dialog)
        with self._lock:
            state = self._state(scope_id)
            state.last_bot_reply_mono = now
            # Legacy deliberately did not open sticky follow-up dialog after a
            # proactive chime/bubble, unless the caller explicitly requests
            # refreshing dialog momentum (e.g. a genuine text reply to a speaker).
            if should_refresh:
                state.dialog_mark_mono = now
                if sender_id:
                    state.dialog_marks_by_sender[sender_id] = now
                    if len(state.dialog_marks_by_sender) > 64:
                        oldest = min(
                            state.dialog_marks_by_sender,
                            key=state.dialog_marks_by_sender.__getitem__,
                        )
                        state.dialog_marks_by_sender.pop(oldest, None)
            state.ambient_counter = 0
            if proactive:
                state.last_proactive_mono = now

    def finish_turn(self, scope_id: str, *, replied: bool) -> None:
        del replied  # interval accounting is identical for skip and reply
        now = self._clock()
        with self._lock:
            state = self._state(scope_id)
            times = [a.at_mono for a in state.arrivals if a.at_mono > 0]
            state.previous_interval = state.current_interval
            state.current_interval = mean_message_interval(times)
            state.last_planner_mono = now
            state.silence_generation += 1

    def snapshot(
        self,
        scope_id: str,
        *,
        batch_size: int = 1,
        batch_span_s: float = 0.0,
        sender_id: str = "",
    ) -> CadenceFacts:
        with self._lock:
            state = self._state(scope_id)
            facts = self._facts_locked(
                scope_id, state, self._clock(), sender_id=sender_id
            )
        return replace(
            facts,
            batch_size=max(1, int(batch_size)),
            batch_span_s=max(0.0, float(batch_span_s)),
        )

    def ambient_counter(self, scope_id: str) -> int:
        with self._lock:
            return self._state(scope_id).ambient_counter

    def repeater_state(
        self, scope_id: str
    ) -> tuple[str, str, tuple[str, ...], float, bool] | None:
        with self._lock:
            state = self._states.get(scope_id)
            if state is None or not state.repeater_key:
                return None
            return (
                state.repeater_key,
                state.repeater_raw,
                tuple(sorted(state.repeater_senders)),
                state.repeater_last_wall,
                state.repeater_triggered,
            )

    def next_wake_at(self, scope_id: str) -> float | None:
        """Predicted silence deadline in monotonic seconds (diagnostic/Phase 2)."""
        if not self.config.silence_wake:
            return None
        with self._lock:
            state = self._states.get(scope_id)
            if state is None or state.last_arrival_mono is None:
                return None
            if (
                state.last_bot_reply_mono is not None
                and state.last_bot_reply_mono >= state.last_arrival_mono
            ):
                return None
            times = [a.at_mono for a in state.arrivals if a.at_mono > 0]
            interval = predict_message_interval(
                mean_message_interval(times), state.previous_interval
            )
            if interval is None:
                return None
            return state.last_arrival_mono + max(0.0, interval)

    def consume_wake(self, scope_id: str, generation: int) -> bool:
        with self._lock:
            state = self._state(scope_id)
            if int(generation) != state.silence_generation:
                return False
            if state.silence_handled_generation >= int(generation):
                return False
            state.silence_handled_generation = int(generation)
            return True

    def reset(self, scope_id: str) -> None:
        with self._lock:
            self._states.pop(scope_id, None)
