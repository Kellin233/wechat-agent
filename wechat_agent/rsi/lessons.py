"""Versioned Behavioral Lessons Store and Metadata-Only Feedback Logger.

Strict boundaries enforced in code:
- `lessons` stores behavioral guidance rules ONLY (never personal facts, nicknames, or chat quotes).
- `behavior_key` is restricted to a finite enum.
- Each `(lesson_key, revision)` is immutable once written.
- Lifecycle: `candidate -> verified -> active -> retired`.
- At most ONE `active` revision per `(scope_id, behavior_key)` enforced inside an atomic transaction.
- Scope-specific active lesson overrides `global` for the same `behavior_key` (only one injected).
- Lessons tied to a specific `tool_name` are NEVER injected when that tool is disabled or unauthorized.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Any, Collection, Sequence

from wechat_agent.storage.db import Database

VALID_BEHAVIOR_KEYS = frozenset({
    "preference_write",
    "reminder_intent",
    "tool_routing",
    "quote_capture",
    "reply_conciseness",
})

BEHAVIOR_DEFAULT_TOOL: dict[str, str] = {
    "preference_write": "memory",
    "reminder_intent": "reminder",
    "quote_capture": "save_quote",
    "tool_routing": "",
    "reply_conciseness": "",
}

VALID_STATUSES = frozenset({"candidate", "verified", "active", "retired"})
MAX_GUIDANCE_CHARS = 180
MAX_INJECTED_LESSONS = 2

# Reject obvious raw user identifiers or chat-log quotes inside behavioral guidance
_FORBIDDEN_GUIDANCE_RE = re.compile(r"(wxid_[a-zA-Z0-9_-]+|@chatroom|\[\d{2}:\d{2}\s)")

# Explicit user correction & bug complaint cues (metadata-only implicit feedback signal)
_CORRECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("explicit_not_me", re.compile(r"(我说的是别人|不是我|说的是他|说的是她|替别人)")),
    ("explicit_dont_remember", re.compile(r"(别替我记|别记这个|不要记这个|别乱记|删掉刚才那条记忆)")),
    ("explicit_misremembered", re.compile(r"(记错了|理解错了|别给我设|取消刚才)")),
    (
        "explicit_bug_report",
        re.compile(
            r"(时区不对|不是东八区|时间不对|时间错了|只能(?:查|统计)\d+|查不到历史|漏了|少统计|"
            r"记到.{0,6}名下|算错了|统计错|不回消息|没反应|报错了|出\s*bug|有\s*bug|链接没解析|读不到图)",
            re.IGNORECASE,
        ),
    ),
    ("explicit_tool_failure_pushback", re.compile(r"(答非所问|没帮我设|又没设|智障|好蠢|有点垃圾|^垃圾$|全列出来)")),
)


@dataclass(frozen=True)
class LessonRecord:
    id: int
    lesson_key: str
    revision: int
    scope_id: str
    behavior_key: str
    tool_name: str
    guidance: str
    target_failure: str
    guard_note: str
    evidence_refs: tuple[str, ...]
    parent_revision: int
    status: str
    eval_run_id: str
    approved_by: str
    note: str
    created_at: float
    updated_at: float

    @property
    def ref(self) -> str:
        return f"{self.lesson_key}@r{self.revision}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "lesson_key": self.lesson_key,
            "revision": self.revision,
            "ref": self.ref,
            "scope_id": self.scope_id,
            "behavior_key": self.behavior_key,
            "tool_name": self.tool_name,
            "guidance": self.guidance,
            "target_failure": self.target_failure,
            "guard_note": self.guard_note,
            "evidence_refs": list(self.evidence_refs),
            "parent_revision": self.parent_revision,
            "status": self.status,
            "eval_run_id": self.eval_run_id,
            "approved_by": self.approved_by,
            "note": self.note,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


def validate_guidance(guidance: str) -> str:
    cleaned = " ".join((guidance or "").strip().split())
    if not cleaned:
        raise ValueError("Lesson guidance must not be empty.")
    if len(cleaned) > MAX_GUIDANCE_CHARS:
        raise ValueError(f"Lesson guidance exceeds {MAX_GUIDANCE_CHARS} chars ({len(cleaned)}).")
    if _FORBIDDEN_GUIDANCE_RE.search(cleaned):
        raise ValueError("Lesson guidance must be a general behavioral rule without user IDs or chat logs.")
    return cleaned


def detect_feedback_signal(text: str) -> str:
    """Return a coarse correction signal kind if text matches explicit user pushback, else ''."""
    s = (text or "").strip()
    if not s or len(s) > 120:
        return ""
    for kind, pat in _CORRECTION_PATTERNS:
        if pat.search(s):
            return kind
    return ""


# Objective, metadata-only signals for bot-turn auditing (never store the source text).
_CAPABILITY_REFUSAL_RE = re.compile(r"(没办法|做不到|无法|不支持|下载不下来|不能处理)")
_FEATURE_REQUEST_RE = re.compile(r"(能不能|能否|可不可以|做成|建议|支持)")


def detect_capability_refusal(final_reply: str) -> bool:
    """True when the bot's final reply admits a capability boundary (coarse cue)."""
    s = (final_reply or "").strip()
    return bool(s) and bool(_CAPABILITY_REFUSAL_RE.search(s[:600]))


def detect_feature_request(text: str) -> bool:
    """True when a user message carries an explicit feature/suggestion intent cue."""
    s = (text or "").strip()
    return bool(s) and bool(_FEATURE_REQUEST_RE.search(s[:240]))


class LessonStore:
    """Versioned SQLite store for behavioral lessons and metadata-only feedback events."""

    def __init__(self, db: Database) -> None:
        self._db = db

    @staticmethod
    def _row_to_record(row: Any) -> LessonRecord:
        try:
            refs = tuple(str(x) for x in json.loads(row["evidence_refs"] or "[]"))
        except Exception:
            refs = ()
        return LessonRecord(
            id=int(row["id"]),
            lesson_key=str(row["lesson_key"]),
            revision=int(row["revision"]),
            scope_id=str(row["scope_id"]),
            behavior_key=str(row["behavior_key"]),
            tool_name=str(row["tool_name"] or ""),
            guidance=str(row["guidance"]),
            target_failure=str(row["target_failure"] or ""),
            guard_note=str(row["guard_note"] or ""),
            evidence_refs=refs,
            parent_revision=int(row["parent_revision"] or 0),
            status=str(row["status"]),
            eval_run_id=str(row["eval_run_id"] or ""),
            approved_by=str(row["approved_by"] or ""),
            note=str(row["note"] or ""),
            created_at=float(row["created_at"]),
            updated_at=float(row["updated_at"]),
        )

    def propose_candidate(
        self,
        *,
        behavior_key: str,
        guidance: str,
        scope_id: str = "global",
        lesson_key: str = "",
        tool_name: str | None = None,
        target_failure: str = "",
        guard_note: str = "",
        evidence_refs: Sequence[str] = (),
        parent_revision: int = 0,
        note: str = "",
    ) -> LessonRecord:
        """Create a new immutable `candidate` revision. Never activates directly."""
        if behavior_key not in VALID_BEHAVIOR_KEYS:
            raise ValueError(f"Unsupported behavior_key: {behavior_key!r}")
        cleaned_guidance = validate_guidance(guidance)
        resolved_scope = (scope_id or "global").strip()
        resolved_key = (lesson_key or f"{resolved_scope}:{behavior_key}").strip()
        resolved_tool = (
            BEHAVIOR_DEFAULT_TOOL.get(behavior_key, "")
            if tool_name is None
            else tool_name.strip()
        )
        now = time.time()

        with self._db.transaction() as conn:
            row = conn.execute(
                "SELECT COALESCE(MAX(revision), 0) AS max_rev FROM lessons WHERE lesson_key = ?",
                (resolved_key,),
            ).fetchone()
            next_rev = int(row["max_rev"]) + 1 if row is not None else 1
            conn.execute(
                """
                INSERT INTO lessons (
                    lesson_key, revision, scope_id, behavior_key, tool_name,
                    guidance, target_failure, guard_note, evidence_refs,
                    parent_revision, status, eval_run_id, approved_by, note,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'candidate', '', '', ?, ?, ?)
                """,
                (
                    resolved_key,
                    next_rev,
                    resolved_scope,
                    behavior_key,
                    resolved_tool,
                    cleaned_guidance,
                    target_failure.strip()[:240],
                    guard_note.strip()[:240],
                    json.dumps(list(evidence_refs), ensure_ascii=False),
                    int(parent_revision),
                    note.strip()[:240],
                    now,
                    now,
                ),
            )
            inserted = conn.execute(
                "SELECT * FROM lessons WHERE lesson_key = ? AND revision = ?",
                (resolved_key, next_rev),
            ).fetchone()
        return self._row_to_record(inserted)

    def get(self, lesson_key: str, revision: int) -> LessonRecord | None:
        with self._db.read() as conn:
            row = conn.execute(
                "SELECT * FROM lessons WHERE lesson_key = ? AND revision = ?",
                (lesson_key, int(revision)),
            ).fetchone()
        return self._row_to_record(row) if row is not None else None

    def list_lessons(
        self,
        *,
        scope_id: str | None = None,
        behavior_key: str | None = None,
        status: str | None = None,
        limit: int = 50,
    ) -> list[LessonRecord]:
        clauses: list[str] = []
        params: list[Any] = []
        if scope_id is not None:
            clauses.append("scope_id = ?")
            params.append(scope_id)
        if behavior_key is not None:
            clauses.append("behavior_key = ?")
            params.append(behavior_key)
        if status is not None:
            clauses.append("status = ?")
            params.append(status)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._db.read() as conn:
            rows = conn.execute(
                f"SELECT * FROM lessons {where_sql} ORDER BY id DESC LIMIT ?",
                (*params, max(1, int(limit))),
            ).fetchall()
        return [self._row_to_record(r) for r in rows]

    def mark_verified(
        self,
        lesson_key: str,
        revision: int,
        *,
        eval_run_id: str,
        note: str = "",
    ) -> LessonRecord:
        """Promote `candidate -> verified` ONLY when bound to a passing sealed-holdout eval_run."""
        run_id = eval_run_id.strip()
        if not run_id:
            raise ValueError("eval_run_id is required to mark a lesson verified.")
        expected_ref = f"{lesson_key}@r{int(revision)}"
        now = time.time()
        with self._db.transaction() as conn:
            row = conn.execute(
                "SELECT * FROM lessons WHERE lesson_key = ? AND revision = ?",
                (lesson_key, int(revision)),
            ).fetchone()
            if row is None:
                raise KeyError(f"Lesson not found: {expected_ref}")
            if str(row["status"]) != "candidate":
                raise ValueError(
                    f"Only 'candidate' lessons can be marked verified (got {row['status']!r})."
                )

            run_row = conn.execute(
                "SELECT * FROM eval_runs WHERE run_id = ?", (run_id,)
            ).fetchone()
            if run_row is None:
                raise ValueError(f"Unknown eval_run_id: {run_id!r}")
            if str(run_row["split"]) != "holdout":
                raise ValueError(
                    f"eval_run {run_id!r} must be on 'holdout' split (got {run_row['split']!r})."
                )
            if int(run_row["l0_passed"]) != 1:
                raise ValueError(f"eval_run {run_id!r} did not pass L0 security gate.")
            if str(run_row["gate_decision"]) != "pass":
                raise ValueError(
                    f"eval_run {run_id!r} gate_decision is {run_row['gate_decision']!r}, expected 'pass'."
                )
            if str(run_row["candidate_ref"]) != expected_ref:
                raise ValueError(
                    f"eval_run {run_id!r} evaluated {run_row['candidate_ref']!r}, not {expected_ref!r}."
                )
            fp = json.loads(run_row["fingerprint_json"] or "{}")
            eval_behavior = str(fp.get("behavior_key") or run_row["suite_name"] or "").strip()
            if eval_behavior != str(row["behavior_key"]):
                raise ValueError(
                    f"eval_run {run_id!r} behavior {eval_behavior!r} != lesson behavior {row['behavior_key']!r}."
                )

            conn.execute(
                """
                UPDATE lessons
                SET status = 'verified', eval_run_id = ?, note = ?, updated_at = ?
                WHERE lesson_key = ? AND revision = ?
                """,
                (run_id, note.strip()[:240], now, lesson_key, int(revision)),
            )
            updated = conn.execute(
                "SELECT * FROM lessons WHERE lesson_key = ? AND revision = ?",
                (lesson_key, int(revision)),
            ).fetchone()
        return self._row_to_record(updated)

    def approve(
        self,
        lesson_key: str,
        revision: int,
        *,
        approved_by: str,
        note: str = "",
    ) -> LessonRecord:
        """Atomically activate a `verified` lesson, retiring any prior active lesson in the same slot."""
        if not approved_by.strip():
            raise ValueError("approved_by operator is required.")
        now = time.time()
        with self._db.transaction() as conn:
            row = conn.execute(
                "SELECT * FROM lessons WHERE lesson_key = ? AND revision = ?",
                (lesson_key, int(revision)),
            ).fetchone()
            if row is None:
                raise KeyError(f"Lesson not found: {lesson_key}@r{revision}")
            status = str(row["status"])
            if status != "verified":
                raise ValueError(
                    f"Lesson {lesson_key}@r{revision} must be 'verified' before approval (status={status!r})."
                )
            scope_id = str(row["scope_id"])
            behavior_key = str(row["behavior_key"])

            # Retire any currently active lesson for the exact same (scope_id, behavior_key)
            conn.execute(
                """
                UPDATE lessons
                SET status = 'retired', note = ?, updated_at = ?
                WHERE scope_id = ? AND behavior_key = ? AND status = 'active'
                """,
                (f"superseded_by:{lesson_key}@r{revision}", now, scope_id, behavior_key),
            )
            conn.execute(
                """
                UPDATE lessons
                SET status = 'active', approved_by = ?, note = ?, updated_at = ?
                WHERE lesson_key = ? AND revision = ?
                """,
                (approved_by.strip(), note.strip()[:240], now, lesson_key, int(revision)),
            )
            activated = conn.execute(
                "SELECT * FROM lessons WHERE lesson_key = ? AND revision = ?",
                (lesson_key, int(revision)),
            ).fetchone()
        return self._row_to_record(activated)

    def deactivate(
        self,
        *,
        scope_id: str,
        behavior_key: str,
        operator: str,
        reason: str = "",
    ) -> LessonRecord | None:
        """Explicitly retire the active lesson for `(scope_id, behavior_key)` without activating another."""
        if not operator.strip():
            raise ValueError("operator is required to deactivate a lesson.")
        now = time.time()
        with self._db.transaction() as conn:
            active_row = conn.execute(
                """
                SELECT * FROM lessons
                WHERE scope_id = ? AND behavior_key = ? AND status = 'active'
                LIMIT 1
                """,
                (scope_id, behavior_key),
            ).fetchone()
            if active_row is None:
                return None
            conn.execute(
                "UPDATE lessons SET status = 'retired', note = ?, updated_at = ? WHERE id = ?",
                (f"deactivated_by:{operator.strip()}:{reason.strip()[:160]}", now, active_row["id"]),
            )
            refreshed = conn.execute("SELECT * FROM lessons WHERE id = ?", (active_row["id"],)).fetchone()
        return self._row_to_record(refreshed)

    def rollback(
        self,
        *,
        scope_id: str,
        behavior_key: str,
        operator: str,
        reason: str = "",
        target_ref: str | None = None,
    ) -> tuple[LessonRecord, LessonRecord]:
        """Atomically swap active lesson back to a previously approved revision.

        Resolves & validates the exact target BEFORE retiring the current active revision so a
        missing/unapproved target aborts the whole transaction cleanly (never leaves the slot empty).
        Use `deactivate()` when intentionally disabling a rule with no replacement.
        """
        if not operator.strip():
            raise ValueError("operator is required for rollback.")
        now = time.time()
        with self._db.transaction() as conn:
            active_row = conn.execute(
                """
                SELECT * FROM lessons
                WHERE scope_id = ? AND behavior_key = ? AND status = 'active'
                LIMIT 1
                """,
                (scope_id, behavior_key),
            ).fetchone()
            if active_row is None:
                raise ValueError(f"No active lesson to rollback for ({scope_id}, {behavior_key}).")

            if target_ref is not None:
                if "@r" not in target_ref:
                    raise ValueError(f"Invalid target_ref (expected '<key>@r<rev>'): {target_ref!r}")
                t_key, t_rev_s = target_ref.rsplit("@r", 1)
                restored_row = conn.execute(
                    """
                    SELECT * FROM lessons
                    WHERE lesson_key = ? AND revision = ?
                      AND scope_id = ? AND behavior_key = ?
                      AND status = 'retired' AND approved_by != '' AND eval_run_id != ''
                    LIMIT 1
                    """,
                    (t_key, int(t_rev_s), scope_id, behavior_key),
                ).fetchone()
                if restored_row is None:
                    raise ValueError(
                        f"Rollback target {target_ref!r} not found as a previously approved revision in ({scope_id}, {behavior_key})."
                    )
            else:
                # Default: most recently superseded (NOT rolled-back) previously approved revision
                restored_row = conn.execute(
                    """
                    SELECT * FROM lessons
                    WHERE scope_id = ? AND behavior_key = ? AND id != ?
                      AND status = 'retired' AND approved_by != '' AND eval_run_id != ''
                      AND note NOT LIKE 'rollback_by:%'
                    ORDER BY updated_at DESC, revision DESC LIMIT 1
                    """,
                    (scope_id, behavior_key, active_row["id"]),
                ).fetchone()
                if restored_row is None:
                    raise ValueError(
                        f"No prior healthy approved revision available to rollback ({scope_id}, {behavior_key}); use deactivate() to disable."
                    )

            conn.execute(
                "UPDATE lessons SET status = 'retired', note = ?, updated_at = ? WHERE id = ?",
                (f"rollback_by:{operator.strip()}:{reason.strip()[:160]}", now, active_row["id"]),
            )
            conn.execute(
                "UPDATE lessons SET status = 'active', approved_by = ?, note = ?, updated_at = ? WHERE id = ?",
                (
                    operator.strip(),
                    f"restored_by_rollback:{reason.strip()[:160]}",
                    now,
                    restored_row["id"],
                ),
            )
            retired_fresh = conn.execute("SELECT * FROM lessons WHERE id = ?", (active_row["id"],)).fetchone()
            restored_fresh = conn.execute("SELECT * FROM lessons WHERE id = ?", (restored_row["id"],)).fetchone()

        return self._row_to_record(retired_fresh), self._row_to_record(restored_fresh)

    def select_active_for_turn(
        self,
        *,
        scope_id: str,
        allowed_tool_names: Collection[str],
        max_lessons: int = MAX_INJECTED_LESSONS,
    ) -> list[dict[str, Any]]:
        """Select up to `max_lessons` active lessons for this turn.

        Rules:
        - Scope-specific active lesson overrides `global` for the same `behavior_key` (only 1 taken).
        - If a lesson has a `tool_name`, it is skipped when that tool is not enabled/authorized.
        """
        allowed_set = set(allowed_tool_names)
        with self._db.read() as conn:
            rows = conn.execute(
                """
                SELECT * FROM lessons
                WHERE status = 'active' AND scope_id IN (?, 'global')
                ORDER BY
                    CASE WHEN scope_id = ? THEN 0 ELSE 1 END ASC,
                    revision DESC
                """,
                (scope_id, scope_id),
            ).fetchall()

        chosen: list[dict[str, Any]] = []
        seen_behaviors: set[str] = set()
        for row in rows:
            rec = self._row_to_record(row)
            if rec.behavior_key in seen_behaviors:
                continue
            if rec.tool_name and rec.tool_name not in allowed_set:
                continue
            seen_behaviors.add(rec.behavior_key)
            chosen.append(rec.to_dict())
            if len(chosen) >= max(1, int(max_lessons)):
                break
        return chosen

    def record_feedback(
        self,
        *,
        scope_id: str,
        signal_kind: str,
        event_id: str = "",
        turn_id: str = "",
        actor_id: str = "",
        lesson_refs: Sequence[str] = (),
        observed_ops: Sequence[dict[str, Any]] = (),
        signal_note: str = "",
        attribution: str = "",
    ) -> int:
        """Record metadata-only feedback event (never copies raw DM text)."""
        now = time.time()
        with self._db.transaction() as conn:
            cur = conn.execute(
                """
                INSERT INTO feedback_events (
                    scope_id, event_id, turn_id, actor_id,
                    lesson_refs_json, observed_ops_json,
                    signal_kind, signal_note, attribution, reviewed, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
                """,
                (
                    scope_id,
                    event_id,
                    turn_id,
                    actor_id,
                    json.dumps(list(lesson_refs), ensure_ascii=False),
                    json.dumps(list(observed_ops), ensure_ascii=False),
                    signal_kind.strip(),
                    signal_note.strip()[:160],
                    attribution.strip()[:120],
                    now,
                ),
            )
            return int(cur.lastrowid)

    def list_feedback(self, *, unreviewed_only: bool = True, limit: int = 50) -> list[dict[str, Any]]:
        where_sql = "WHERE reviewed = 0" if unreviewed_only else ""
        with self._db.read() as conn:
            rows = conn.execute(
                f"SELECT * FROM feedback_events {where_sql} ORDER BY id DESC LIMIT ?",
                (max(1, int(limit)),),
            ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            out.append(
                {
                    "id": int(r["id"]),
                    "scope_id": str(r["scope_id"]),
                    "event_id": str(r["event_id"]),
                    "turn_id": str(r["turn_id"]),
                    "actor_id": str(r["actor_id"]),
                    "lesson_refs": json.loads(r["lesson_refs_json"] or "[]"),
                    "observed_ops": json.loads(r["observed_ops_json"] or "[]"),
                    "signal_kind": str(r["signal_kind"]),
                    "signal_note": str(r["signal_note"]),
                    "attribution": str(r["attribution"]),
                    "reviewed": bool(r["reviewed"]),
                    "created_at": float(r["created_at"]),
                }
            )
        return out
