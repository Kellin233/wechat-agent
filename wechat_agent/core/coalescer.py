"""Unified synchronous TurnCoalescer for empty-@ debounce, burst coalescing, and prompt/output dedup.

Extracted out of `SessionRuntime.handle_event()` so concurrency buffers, condition variables,
and deduplication windows live in one clean, independently testable state machine.
"""

from __future__ import annotations

import re
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from wechat_agent.core.planner import PlannerTrigger

_DEDUP_STRIP_RE = re.compile(r"[\s，。！？、~～….,!?:;'\"()（）【】\[\]《》<>—\-_]+")

_PLANNER_TRIGGER_RANK: dict[str | None, int] = {
    None: 0,
    "alias_hit": 1,
    "active_dialog": 2,
    "free_reply": 3,
    "group_repeater": 4,
    "ambient_bubble": 5,
    "empty_mention": 6,
    "queued_followup": 7,
    "silence_wake": 8,
}


def stronger_planner_trigger(
    a: PlannerTrigger | None, b: PlannerTrigger | None
) -> PlannerTrigger | None:
    return a if _PLANNER_TRIGGER_RANK.get(a, 99) <= _PLANNER_TRIGGER_RANK.get(b, 99) else b


def normalize_dedup_text(text: str) -> str:
    return _DEDUP_STRIP_RE.sub("", (text or "").strip()).lower()


_AT_TOKEN_STRIP_RE = re.compile(r"@[^\s\u2005]+")
_RETRY_PREFIXES = ("帮我", "请你", "麻烦你", "麻烦", "给我", "请", "再")
_RETRY_SUFFIX_RE = re.compile(r"(?:一下|下|呢|吗|吧|啊|呀|哦|嘛)+$")
_URGENT_FOLLOWUP_RE = re.compile(
    r"^(?:怎么还没好吗|怎么还没好|怎么还没|怎么还|好了没有|好了没|好了吗|好没|"
    r"快点|快一点|赶紧|还没好吗|还没好|咋还没好|咋还没|"
    r"怎么这么慢|催一下|麻烦快点|急死了)+$"
)
_NON_RETRY_ACK_RE = re.compile(
    r"^(?:(?:好的|好吧|谢谢|感谢|多谢|收到|明白|知道了|在吗|在不在|人呢|还在吗|"
    r"没问题|可以|行|好|嗯|恩|哦|ok)(?:啦|了|呀|啊|哦|呢|吧|哈|的)*)+$"
)


def _strip_mentions_for_intent(text: str) -> str:
    return _AT_TOKEN_STRIP_RE.sub("", (text or "").strip())


def _strip_retry_affixes(norm: str) -> tuple[str, bool]:
    """Trim only boundary politeness/retry affixes; never delete single chars cross-word."""
    raw = norm
    trimmed = False
    changed = True
    while changed:
        changed = False
        for prefix in _RETRY_PREFIXES:
            if raw.startswith(prefix) and len(raw) > len(prefix):
                raw = raw[len(prefix) :]
                trimmed = True
                changed = True
                break
    m = _RETRY_SUFFIX_RE.search(raw)
    if m is not None and m.start() > 0:
        raw = raw[: m.start()]
        trimmed = True
    return raw, trimmed


def normalize_followup_intent(text: str) -> str:
    norm = normalize_dedup_text(_strip_mentions_for_intent(text))
    core, _ = _strip_retry_affixes(norm)
    return core


def is_same_intent_followup(primary_text: str, followup_text: str) -> bool:
    """Conservatively match a same-user retry/urge for the same in-flight request.

    Never treats pure acknowledgements/thanks/presence checks as retries, and never
    strips single filler characters globally (which caused accidental substring merges).
    """
    p_raw = normalize_dedup_text(_strip_mentions_for_intent(primary_text))
    f_raw = normalize_dedup_text(_strip_mentions_for_intent(followup_text))
    if not p_raw or not f_raw:
        return False
    if _NON_RETRY_ACK_RE.fullmatch(f_raw):
        return False
    if p_raw == f_raw:
        return True
    if _URGENT_FOLLOWUP_RE.fullmatch(f_raw):
        return True
    p_core, _ = _strip_retry_affixes(p_raw)
    f_core, f_trimmed = _strip_retry_affixes(f_raw)
    if not p_core or not f_core:
        return False
    if p_core == f_core:
        return True
    # A shorter retry of the same leading action is accepted only when it is clearly
    # retry-shaped: boundary-trimmed particle or the primary continues with "一下".
    if len(f_core) >= 2 and len(f_core) < len(p_core) and p_core.startswith(f_core):
        remainder = p_core[len(f_core) :]
        if f_trimmed or remainder.startswith("一下"):
            return True
    return False


def char_bigram_jaccard(a: str, b: str) -> float:
    if len(a) < 2 or len(b) < 2:
        return 1.0 if a == b else 0.0
    sa = {a[i : i + 2] for i in range(len(a) - 1)}
    sb = {b[i : i + 2] for i in range(len(b) - 1)}
    union = len(sa | sb)
    return (len(sa & sb) / union) if union else 0.0


def is_same_group_prompt(norm_a: str, norm_b: str) -> bool:
    if len(norm_a) < 2 or len(norm_b) < 2:
        return False
    if norm_a == norm_b:
        return True
    if len(norm_a) >= 6 and len(norm_b) >= 6 and char_bigram_jaccard(norm_a, norm_b) >= 0.85:
        return True
    return False


def merge_burst_texts(texts: Sequence[str]) -> str:
    """Collapse exact/consecutive duplicates in a user burst while preserving distinct intents."""
    deduped: list[str] = []
    seen_norm: set[str] = set()
    for t in texts:
        cleaned = (t or "").strip()
        if not cleaned:
            continue
        norm = re.sub(r"\s+", "", cleaned).lower()
        if norm in seen_norm:
            continue
        seen_norm.add(norm)
        deduped.append(cleaned)
    return "\n".join(deduped)


@dataclass
class EmptyMentionBuffer:
    """Same-sender follow-ups that arrive after a pure (text-less) @ mention."""

    texts: list[str] = field(default_factory=list)
    media: list[Any] = field(default_factory=list)
    first_at: float = 0.0
    last_at: float = 0.0


@dataclass
class BurstBuffer:
    texts: list[str] = field(default_factory=list)
    media: list[Any] = field(default_factory=list)
    mentioned: bool = False
    allow_semantic_skip: bool = True
    planner_trigger: PlannerTrigger | None = None
    first_at: float = 0.0
    last_at: float = 0.0
    coalesced_task_ids: list[str] = field(default_factory=list)
    co_senders: list[str] = field(default_factory=list)
    primary_norm: str = ""
    leader_privileged: bool = False


@dataclass
class InflightTurn:
    scope_id: str
    sender_id: str
    text: str
    started_at: float = 0.0
    waiters: list[str] = field(default_factory=list)
    resolved: bool = False
    reply_committed: bool = False
    done_reason: str = ""


@dataclass(frozen=True)
class CoalesceOutcome:
    """Result of waiting on either empty-@ debounce or burst coalescing."""

    is_leader: bool
    done_reason: str = ""
    merged_text: str = ""
    media: tuple[Any, ...] = ()
    mentioned: bool = False
    allow_semantic_skip: bool = True
    planner_trigger: PlannerTrigger | None = None
    co_senders: tuple[str, ...] = ()
    batch_size: int = 1
    batch_span_s: float = 0.0
    empty_no_content: bool = False
    claimed_group_prompt: bool = False
    claimed_prompt_text: str = ""


class TurnCoalescer:
    """Owns empty-@ debounce, same/cross-speaker burst coalescing, and prompt/output dedup."""

    def __init__(
        self,
        *,
        output_dedup_window_s: float = 45.0,
        group_prompt_dedup_window_s: float = 15.0,
        inflight_turn_ttl_s: float = 120.0,
    ) -> None:
        self.output_dedup_window_s = float(output_dedup_window_s)
        self.group_prompt_dedup_window_s = float(group_prompt_dedup_window_s)
        self.inflight_turn_ttl_s = float(inflight_turn_ttl_s)

        self._dedup_lock = threading.Lock()
        self._recent_outbound: dict[str, deque[tuple[float, str]]] = {}
        self._recent_group_prompts: dict[str, deque[tuple[float, str, str]]] = {}

        self.burst_cond = threading.Condition()
        self.burst_buffers: dict[tuple[str, str], BurstBuffer] = {}

        self.empty_mention_cond = threading.Condition()
        self.empty_mention_buffers: dict[tuple[str, str], EmptyMentionBuffer] = {}

        self._inflight_cond = threading.Condition()
        self._inflight_turns: dict[tuple[str, str], InflightTurn] = {}

    # ------------------------------------------------------------------ dedup
    def is_duplicate_outbound(self, scope_id: str, text: str) -> bool:
        window_s = self.output_dedup_window_s
        if window_s <= 0:
            return False
        norm = normalize_dedup_text(text)
        if len(norm) < 2:
            return False
        now = time.time()
        with self._dedup_lock:
            ring = self._recent_outbound.get(scope_id)
            if not ring:
                return False
            while ring and (now - ring[0][0]) > window_s:
                ring.popleft()
            for _, prev in ring:
                if norm == prev:
                    return True
                if len(norm) >= 12 and len(prev) >= 12 and char_bigram_jaccard(norm, prev) >= 0.80:
                    return True
        return False

    def record_outbound_text(self, scope_id: str, text: str) -> None:
        window_s = self.output_dedup_window_s
        if window_s <= 0:
            return
        norm = normalize_dedup_text(text)
        if len(norm) < 2:
            return
        now = time.time()
        with self._dedup_lock:
            ring = self._recent_outbound.setdefault(scope_id, deque(maxlen=10))
            while ring and (now - ring[0][0]) > window_s:
                ring.popleft()
            ring.append((now, norm))

    def claim_or_dedup_group_prompt(self, scope_id: str, sender_id: str, text: str) -> bool:
        window_s = self.group_prompt_dedup_window_s
        if window_s <= 0:
            return False
        norm = normalize_dedup_text(text)
        if len(norm) < 2:
            return False
        now = time.time()
        with self._dedup_lock:
            ring = self._recent_group_prompts.setdefault(scope_id, deque(maxlen=16))
            while ring and (now - ring[0][0]) > window_s:
                ring.popleft()
            for _, prev_sender, prev_norm in ring:
                if prev_sender != sender_id and is_same_group_prompt(norm, prev_norm):
                    return True
            ring.append((now, sender_id, norm))
        return False

    def release_group_prompt(self, scope_id: str, sender_id: str, text: str) -> None:
        norm = normalize_dedup_text(text)
        if len(norm) < 2:
            return
        with self._dedup_lock:
            ring = self._recent_group_prompts.get(scope_id)
            if not ring:
                return
            kept = deque(
                (ts, sid, pnorm)
                for ts, sid, pnorm in ring
                if not (sid == sender_id and pnorm == norm)
            )
            self._recent_group_prompts[scope_id] = kept

    # ----------------------------------------------------- in-flight turns
    def _prune_stale_inflight_locked(self, now: float | None = None) -> None:
        """Expire in-flight records whose leader never released them (timeout fallback)."""
        now_m = time.monotonic() if now is None else now
        ttl = self.inflight_turn_ttl_s
        if ttl <= 0:
            return
        stale_keys = [
            key
            for key, turn in self._inflight_turns.items()
            if (now_m - turn.started_at) > ttl
        ]
        for key in stale_keys:
            turn = self._inflight_turns.pop(key, None)
            if turn is not None:
                turn.reply_committed = False
                turn.done_reason = "inflight_timeout"
                turn.resolved = True
        if stale_keys:
            self._inflight_cond.notify_all()

    def begin_inflight_turn(self, *, scope_id: str, sender_id: str, text: str) -> InflightTurn:
        now = time.monotonic()
        turn = InflightTurn(
            scope_id=scope_id,
            sender_id=sender_id,
            text=text or "",
            started_at=now,
        )
        key = (scope_id, sender_id)
        with self._inflight_cond:
            self._prune_stale_inflight_locked(now)
            old = self._inflight_turns.get(key)
            if old is not None and old is not turn:
                old.reply_committed = False
                old.done_reason = "inflight_superseded"
                old.resolved = True
            self._inflight_turns[key] = turn
            self._inflight_cond.notify_all()
        return turn

    def finish_inflight_turn(
        self,
        turn: InflightTurn | None,
        *,
        reply_committed: bool = False,
        done_reason: str = "",
    ) -> None:
        if turn is None:
            return
        key = (turn.scope_id, turn.sender_id)
        with self._inflight_cond:
            if not turn.resolved:
                turn.reply_committed = bool(reply_committed)
                turn.done_reason = done_reason or (
                    "reply_committed" if reply_committed else "turn_not_committed"
                )
                turn.resolved = True
            if self._inflight_turns.get(key) is turn:
                self._inflight_turns.pop(key, None)
            self._inflight_cond.notify_all()

    def match_inflight_followup(
        self,
        *,
        scope_id: str,
        sender_id: str,
        text: str,
    ) -> InflightTurn | None:
        key = (scope_id, sender_id)
        with self._inflight_cond:
            self._prune_stale_inflight_locked()
            cur = self._inflight_turns.get(key)
            if cur is None:
                return None
            if not is_same_intent_followup(cur.text, text):
                return None
            return cur

    def is_same_intent_inflight_followup(
        self,
        *,
        scope_id: str,
        sender_id: str,
        text: str,
    ) -> bool:
        return (
            self.match_inflight_followup(
                scope_id=scope_id,
                sender_id=sender_id,
                text=text,
            )
            is not None
        )

    def register_inflight_waiter(self, turn: InflightTurn | None, task_id: str) -> bool:
        if turn is None:
            return False
        with self._inflight_cond:
            self._prune_stale_inflight_locked()
            if task_id and task_id not in turn.waiters:
                turn.waiters.append(task_id)
            self._inflight_cond.notify_all()
        return True

    def wait_for_inflight_waiter(
        self,
        *,
        scope_id: str,
        sender_id: str,
        timeout_s: float = 2.0,
    ) -> bool:
        """Wait until an active in-flight turn for (scope, sender) has a registered waiter."""
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        key = (scope_id, sender_id)
        with self._inflight_cond:
            while True:
                self._prune_stale_inflight_locked()
                cur = self._inflight_turns.get(key)
                if cur is None:
                    return False
                if cur.waiters:
                    return True
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._inflight_cond.wait(timeout=remaining)

    def wait_for_inflight_outcome(
        self,
        turn: InflightTurn | None,
        *,
        timeout_s: float | None = None,
    ) -> bool:
        """Wait for the leader outcome; True only when the leader committed a reply."""
        if turn is None:
            return False
        now = time.monotonic()
        wait_budget = self.inflight_turn_ttl_s if timeout_s is None else max(0.0, float(timeout_s))
        deadline = now + wait_budget
        key = (turn.scope_id, turn.sender_id)
        with self._inflight_cond:
            while not turn.resolved:
                now = time.monotonic()
                ttl_deadline = (
                    turn.started_at + self.inflight_turn_ttl_s
                    if self.inflight_turn_ttl_s > 0
                    else float("inf")
                )
                remaining = min(deadline, ttl_deadline) - now
                if remaining <= 0:
                    if now >= ttl_deadline:
                        if self._inflight_turns.get(key) is turn:
                            self._inflight_turns.pop(key, None)
                        turn.reply_committed = False
                        turn.done_reason = "inflight_timeout"
                        turn.resolved = True
                    break
                self._inflight_cond.wait(timeout=remaining)
            return bool(turn.resolved and turn.reply_committed)

    # --------------------------------------------------------- empty-@ fold
    def try_fold_into_empty_mention(
        self,
        *,
        scope_id: str,
        sender_id: str,
        text: str,
        media: Sequence[Any],
    ) -> bool:
        """Fold a non-explicit same-sender follow-up into an active bare-@ window."""
        with self.empty_mention_cond:
            buf = self.empty_mention_buffers.get((scope_id, sender_id))
            if buf is None:
                return False
            if text:
                buf.texts.append(text)
            if media:
                buf.media.extend(media)
            buf.last_at = time.monotonic()
            self.empty_mention_cond.notify_all()
            return True

    def coalesce_empty_mention(
        self,
        *,
        scope_id: str,
        sender_id: str,
        plan_window_fn: Callable[[float, float], tuple[float, float]],
    ) -> CoalesceOutcome:
        """Wait for same-sender follow-up text/media after a pure empty `@`."""
        bkey = (scope_id, sender_id)
        t_mono = time.monotonic()
        with self.empty_mention_cond:
            existing = self.empty_mention_buffers.get(bkey)
            if existing is not None:
                existing.last_at = t_mono
                self.empty_mention_cond.notify_all()
                return CoalesceOutcome(is_leader=False, done_reason="coalesced_into_empty_mention")
            self.empty_mention_buffers[bkey] = EmptyMentionBuffer(first_at=t_mono, last_at=t_mono)

        quiet_s, max_wait_s = plan_window_fn(t_mono, t_mono)
        with self.empty_mention_cond:
            buf = self.empty_mention_buffers.get(bkey)
            while buf is not None:
                cur = time.monotonic()
                wait_for = min((buf.last_at + quiet_s) - cur, (buf.first_at + max_wait_s) - cur)
                if wait_for <= 0.0:
                    break
                self.empty_mention_cond.wait(timeout=wait_for)
                buf = self.empty_mention_buffers.get(bkey)
            drained = self.empty_mention_buffers.pop(bkey, buf)

        follow_texts = [t for t in (drained.texts if drained else []) if t]
        follow_media = tuple(drained.media if drained else ())
        batch_size = max(1, 1 + len(follow_texts) + len(follow_media))
        batch_span = max(0.0, drained.last_at - drained.first_at) if drained is not None else 0.0

        if follow_texts or follow_media:
            return CoalesceOutcome(
                is_leader=True,
                merged_text=merge_burst_texts(follow_texts),
                media=follow_media,
                mentioned=True,
                allow_semantic_skip=False,
                planner_trigger=None,
                batch_size=batch_size,
                batch_span_s=batch_span,
                empty_no_content=False,
            )
        return CoalesceOutcome(
            is_leader=True,
            merged_text="",
            media=(),
            mentioned=True,
            allow_semantic_skip=True,
            planner_trigger="empty_mention",
            batch_size=batch_size,
            batch_span_s=batch_span,
            empty_no_content=True,
        )

    # ------------------------------------------------------- burst coalesce
    def coalesce_burst(
        self,
        *,
        scope_id: str,
        sender_id: str,
        sender_name: str,
        is_privileged_actor: bool,
        task_id: str,
        clean_text: str,
        media: Sequence[Any],
        event_direct: bool,
        allow_semantic_skip: bool,
        planner_trigger: PlannerTrigger | None,
        prompt_dedup_eligible: bool,
        plan_window_fn: Callable[[float, float], tuple[float, float]],
        on_follower_arrival: Callable[[], None] | None = None,
    ) -> CoalesceOutcome:
        """Coalesce same-sender rapid messages and unprivileged cross-speaker identical prompts."""
        bkey = (scope_id, sender_id)
        norm_prompt = normalize_dedup_text(clean_text) if prompt_dedup_eligible else ""
        t_mono = time.monotonic()

        claimed_group_prompt = False
        claimed_prompt_text = ""

        with self.burst_cond:
            existing = self.burst_buffers.get(bkey)
            if existing is not None:
                if clean_text:
                    existing.texts.append(clean_text)
                if media:
                    existing.media.extend(media)
                existing.mentioned = existing.mentioned or event_direct
                existing.allow_semantic_skip = existing.allow_semantic_skip and allow_semantic_skip
                existing.planner_trigger = stronger_planner_trigger(
                    existing.planner_trigger, planner_trigger
                )
                existing.last_at = t_mono
                existing.coalesced_task_ids.append(task_id)
                if on_follower_arrival is not None:
                    on_follower_arrival()
                self.burst_cond.notify_all()
                return CoalesceOutcome(is_leader=False, done_reason="coalesced_into_burst")

            peer_buf: BurstBuffer | None = None
            if prompt_dedup_eligible and not is_privileged_actor and len(norm_prompt) >= 2:
                for (s_id, u_id), cand in self.burst_buffers.items():
                    if (
                        s_id == scope_id
                        and u_id != sender_id
                        and not cand.leader_privileged
                        and cand.primary_norm
                        and is_same_group_prompt(norm_prompt, cand.primary_norm)
                    ):
                        peer_buf = cand
                        break
            if peer_buf is not None:
                if sender_name not in peer_buf.co_senders:
                    peer_buf.co_senders.append(sender_name)
                peer_buf.mentioned = peer_buf.mentioned or event_direct
                peer_buf.allow_semantic_skip = peer_buf.allow_semantic_skip and allow_semantic_skip
                peer_buf.planner_trigger = stronger_planner_trigger(
                    peer_buf.planner_trigger, planner_trigger
                )
                peer_buf.last_at = t_mono
                peer_buf.coalesced_task_ids.append(task_id)
                if on_follower_arrival is not None:
                    on_follower_arrival()
                self.burst_cond.notify_all()
                return CoalesceOutcome(is_leader=False, done_reason="coalesced_into_group_burst")

            if prompt_dedup_eligible and self.claim_or_dedup_group_prompt(
                scope_id, sender_id, clean_text
            ):
                return CoalesceOutcome(is_leader=False, done_reason="group_same_prompt_deduped")

            if prompt_dedup_eligible:
                claimed_group_prompt = True
                claimed_prompt_text = clean_text

            buf = BurstBuffer(
                texts=[clean_text] if clean_text else [],
                media=list(media),
                mentioned=event_direct,
                allow_semantic_skip=allow_semantic_skip,
                planner_trigger=planner_trigger,
                first_at=t_mono,
                last_at=t_mono,
                co_senders=[sender_name],
                primary_norm=norm_prompt if prompt_dedup_eligible else "",
                leader_privileged=is_privileged_actor,
            )
            self.burst_buffers[bkey] = buf

        quiet_s, max_wait_s = plan_window_fn(buf.first_at, buf.last_at)
        with self.burst_cond:
            while True:
                cur = time.monotonic()
                wait_for = min((buf.last_at + quiet_s) - cur, (buf.first_at + max_wait_s) - cur)
                if wait_for <= 0.0:
                    break
                self.burst_cond.wait(timeout=wait_for)
            drained = self.burst_buffers.pop(bkey, buf)

        merged_text = merge_burst_texts(drained.texts)
        final_mentioned = drained.mentioned
        final_skip = drained.allow_semantic_skip
        final_trigger = None if (final_mentioned or not final_skip) else drained.planner_trigger
        return CoalesceOutcome(
            is_leader=True,
            merged_text=merged_text or clean_text,
            media=tuple(drained.media),
            mentioned=final_mentioned,
            allow_semantic_skip=final_skip,
            planner_trigger=final_trigger,
            co_senders=tuple(drained.co_senders) if drained.co_senders else (sender_name,),
            batch_size=max(1, len(drained.texts)),
            batch_span_s=max(0.0, drained.last_at - drained.first_at),
            claimed_group_prompt=claimed_group_prompt,
            claimed_prompt_text=claimed_prompt_text,
        )
