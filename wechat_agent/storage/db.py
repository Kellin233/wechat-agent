"""Single SQLite WAL storage layer with explicit transaction boundaries."""

from __future__ import annotations

import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS api_usage (
    id INTEGER PRIMARY KEY,
    started REAL NOT NULL,
    day TEXT NOT NULL,
    scope_id TEXT NOT NULL,
    persona TEXT NOT NULL,
    event_id TEXT NOT NULL,
    model TEXT NOT NULL,
    kind TEXT NOT NULL,
    inputs INTEGER NOT NULL DEFAULT 0,
    cached INTEGER NOT NULL DEFAULT 0,
    outputs INTEGER NOT NULL DEFAULT 0,
    units REAL NOT NULL DEFAULT 0,
    nano INTEGER NOT NULL,
    status TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS usage_period ON api_usage(day,scope_id);
CREATE TABLE IF NOT EXISTS budget_alerts (
    period TEXT NOT NULL, scope_id TEXT NOT NULL, threshold INTEGER NOT NULL,
    PRIMARY KEY(period,scope_id,threshold)
);
CREATE TABLE IF NOT EXISTS scopes (
    scope_id        TEXT PRIMARY KEY,
    scope_type      TEXT NOT NULL,
    conversation_id TEXT NOT NULL UNIQUE,
    display_name    TEXT NOT NULL DEFAULT '',
    context_version INTEGER NOT NULL DEFAULT 1,
    persona         TEXT NOT NULL DEFAULT '',
    enabled         INTEGER NOT NULL DEFAULT 0,
    member_count    INTEGER NOT NULL DEFAULT 0,
    updated_at      REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS memory_items (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    scope_id        TEXT NOT NULL,
    subject_id      TEXT NOT NULL,
    category        TEXT NOT NULL,
    content         TEXT NOT NULL,
    importance      INTEGER NOT NULL DEFAULT 2,
    pinned          INTEGER NOT NULL DEFAULT 0,
    source_event_id TEXT,
    created_at      REAL NOT NULL,
    updated_at      REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_memory_scope_subject
    ON memory_items (scope_id, subject_id, pinned DESC, importance DESC, id DESC);

CREATE TABLE IF NOT EXISTS turns (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    turn_id         TEXT NOT NULL UNIQUE,
    scope_id        TEXT NOT NULL,
    context_version INTEGER NOT NULL,
    actor_id        TEXT NOT NULL,
    actor_name      TEXT NOT NULL,
    messages_json   TEXT NOT NULL,
    created_at      REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_turns_scope_ver
    ON turns (scope_id, context_version, id DESC);

CREATE TABLE IF NOT EXISTS group_messages (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    scope_id        TEXT NOT NULL,
    event_id        TEXT NOT NULL UNIQUE,
    sender_id       TEXT NOT NULL,
    sender_name     TEXT NOT NULL,
    content         TEXT NOT NULL,
    is_bot          INTEGER NOT NULL DEFAULT 0,
    created_at      REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_group_messages_scope_time
    ON group_messages (scope_id, created_at DESC);

CREATE TABLE IF NOT EXISTS inbound_events (
    event_id        TEXT PRIMARY KEY,
    scope_id        TEXT NOT NULL,
    received_at     REAL NOT NULL,
    account_id      TEXT NOT NULL DEFAULT '',
    server_msg_id   TEXT NOT NULL DEFAULT '',
    source_time     REAL NOT NULL DEFAULT 0,
    ingest_mode     TEXT NOT NULL DEFAULT 'live',
    raw_msg_type    TEXT NOT NULL DEFAULT 'legacy_text',
    raw_payload     TEXT NOT NULL DEFAULT '',
    parse_status    TEXT NOT NULL DEFAULT 'ok',
    parser_version  INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE IF NOT EXISTS normalized_messages (
    id                      INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id                TEXT NOT NULL UNIQUE,
    account_id              TEXT NOT NULL DEFAULT '',
    scope_id                TEXT NOT NULL,
    server_msg_id           TEXT NOT NULL DEFAULT '',
    sender_id               TEXT NOT NULL,
    sender_name             TEXT NOT NULL,
    is_bot                  INTEGER NOT NULL DEFAULT 0,
    msg_type                TEXT NOT NULL DEFAULT 'text',
    content                 TEXT NOT NULL DEFAULT '',
    refer_svrid             TEXT NOT NULL DEFAULT '',
    refer_event_id          TEXT NOT NULL DEFAULT '',
    refer_summary           TEXT NOT NULL DEFAULT '',
    mentioned_user_ids_json TEXT NOT NULL DEFAULT '[]',
    media_id                TEXT NOT NULL DEFAULT '',
    media_path              TEXT NOT NULL DEFAULT '',
    media_mime              TEXT NOT NULL DEFAULT '',
    media_summary           TEXT NOT NULL DEFAULT '',
    outbound_command_id     TEXT NOT NULL DEFAULT '',
    source_time             REAL NOT NULL,
    created_at              REAL NOT NULL,
    parser_version          INTEGER NOT NULL DEFAULT 1
);
CREATE INDEX IF NOT EXISTS idx_norm_scope_time
    ON normalized_messages (scope_id, source_time DESC, id DESC);
CREATE INDEX IF NOT EXISTS idx_norm_scope_svrid
    ON normalized_messages (scope_id, server_msg_id);
CREATE INDEX IF NOT EXISTS idx_norm_scope_media
    ON normalized_messages (scope_id, media_id);

CREATE TABLE IF NOT EXISTS forgotten_sources (
    scope_id        TEXT NOT NULL,
    source_event_id TEXT NOT NULL,
    forgotten_at    REAL NOT NULL,
    PRIMARY KEY (scope_id, source_event_id)
);

CREATE TABLE IF NOT EXISTS inbox_tasks (
    task_id         TEXT PRIMARY KEY,
    event_id        TEXT NOT NULL UNIQUE,
    scope_id        TEXT NOT NULL,
    payload_json    TEXT NOT NULL,
    status          TEXT NOT NULL DEFAULT 'pending',
    error           TEXT NOT NULL DEFAULT '',
    created_at      REAL NOT NULL,
    updated_at      REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_inbox_status
    ON inbox_tasks (status, created_at ASC);

CREATE TABLE IF NOT EXISTS outbound_commands (
    command_id      TEXT PRIMARY KEY,
    conversation_id TEXT NOT NULL,
    kind            TEXT NOT NULL DEFAULT 'text',
    text            TEXT NOT NULL DEFAULT '',
    media_url       TEXT NOT NULL DEFAULT '',
    media_file      TEXT NOT NULL DEFAULT '',
    status          TEXT NOT NULL DEFAULT 'pending',
    attempts        INTEGER NOT NULL DEFAULT 0,
    lease_until     REAL NOT NULL DEFAULT 0,
    last_error      TEXT NOT NULL DEFAULT '',
    created_at      REAL NOT NULL,
    updated_at      REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_outbound_status
    ON outbound_commands (status, created_at ASC);
CREATE INDEX IF NOT EXISTS idx_console_received ON normalized_messages(is_bot,created_at DESC,id DESC);
CREATE INDEX IF NOT EXISTS idx_console_sent ON outbound_commands(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_normalized_outbound ON normalized_messages(outbound_command_id) WHERE is_bot=1;
CREATE TABLE IF NOT EXISTS outbound_senders (
    command_id TEXT PRIMARY KEY REFERENCES outbound_commands(command_id) ON DELETE CASCADE,
    account_id TEXT NOT NULL,
    nickname TEXT NOT NULL,
    persona TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS known_members (
    scope_id        TEXT NOT NULL,
    user_id         TEXT NOT NULL,
    display_name    TEXT NOT NULL,
    aliases_json    TEXT NOT NULL DEFAULT '[]',
    last_seen_at    REAL NOT NULL,
    PRIMARY KEY (scope_id, user_id)
);

CREATE TABLE IF NOT EXISTS kv_state (
    key             TEXT PRIMARY KEY,
    value           TEXT NOT NULL,
    updated_at      REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS group_quotes (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    scope_id        TEXT NOT NULL,
    author_id       TEXT NOT NULL,
    author_name     TEXT NOT NULL,
    content         TEXT NOT NULL,
    saved_by_id     TEXT NOT NULL,
    saved_by_name   TEXT NOT NULL,
    created_at      REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_group_quotes_scope
    ON group_quotes (scope_id, id DESC);

CREATE TABLE IF NOT EXISTS reminders (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    scope_id        TEXT NOT NULL,
    conversation_id TEXT NOT NULL,
    creator_id      TEXT NOT NULL,
    creator_name    TEXT NOT NULL DEFAULT '',
    content         TEXT NOT NULL,
    trigger_at      REAL NOT NULL,
    repeat_spec     TEXT NOT NULL DEFAULT '',
    status          TEXT NOT NULL DEFAULT 'active',
    created_at      REAL NOT NULL,
    updated_at      REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_reminders_due
    ON reminders (status, trigger_at ASC);

CREATE TABLE IF NOT EXISTS group_settings (
    scope_id                TEXT PRIMARY KEY,
    conversation_id         TEXT NOT NULL UNIQUE,
    digest_time             TEXT NOT NULL DEFAULT '',
    digest_last_date        TEXT NOT NULL DEFAULT '',
    chime_enabled           INTEGER NOT NULL DEFAULT 0,
    auto_url_summary        INTEGER NOT NULL DEFAULT 0,
    free_reply              INTEGER NOT NULL DEFAULT 0,
    proactive_enabled       INTEGER NOT NULL DEFAULT 0,
    reminder_user_limit     INTEGER NOT NULL DEFAULT 3,
    reminder_group_limit    INTEGER NOT NULL DEFAULT 15,
    auto_memory_user_limit  INTEGER NOT NULL DEFAULT 8,
    cooldown_s              REAL NOT NULL DEFAULT -1,
    hourly_cap              INTEGER NOT NULL DEFAULT -1,
    disabled_tools_json     TEXT NOT NULL DEFAULT '[]',
    updated_at              REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS member_grants (
    scope_id        TEXT NOT NULL,
    user_id         TEXT NOT NULL,
    capability      TEXT NOT NULL,
    granted_by      TEXT NOT NULL,
    created_at      REAL NOT NULL,
    PRIMARY KEY (scope_id, user_id, capability)
);
CREATE INDEX IF NOT EXISTS idx_member_grants_scope
    ON member_grants (scope_id, user_id);

CREATE TABLE IF NOT EXISTS soup_games (
    scope_id        TEXT PRIMARY KEY,
    title           TEXT NOT NULL,
    surface         TEXT NOT NULL,
    truth           TEXT NOT NULL,
    hint            TEXT NOT NULL,
    rounds          INTEGER NOT NULL DEFAULT 0,
    hint_used       INTEGER NOT NULL DEFAULT 0,
    started_at      REAL NOT NULL,
    updated_at      REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS lessons (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    lesson_key      TEXT NOT NULL,
    revision        INTEGER NOT NULL,
    scope_id        TEXT NOT NULL DEFAULT 'global',
    behavior_key    TEXT NOT NULL,
    tool_name       TEXT NOT NULL DEFAULT '',
    guidance        TEXT NOT NULL,
    target_failure  TEXT NOT NULL DEFAULT '',
    guard_note      TEXT NOT NULL DEFAULT '',
    evidence_refs   TEXT NOT NULL DEFAULT '[]',
    parent_revision INTEGER NOT NULL DEFAULT 0,
    status          TEXT NOT NULL DEFAULT 'candidate' CHECK(status IN ('candidate', 'verified', 'active', 'retired')),
    eval_run_id     TEXT NOT NULL DEFAULT '',
    approved_by     TEXT NOT NULL DEFAULT '',
    note            TEXT NOT NULL DEFAULT '',
    created_at      REAL NOT NULL,
    updated_at      REAL NOT NULL,
    UNIQUE(lesson_key, revision)
);
CREATE INDEX IF NOT EXISTS idx_lessons_active
    ON lessons (scope_id, behavior_key, status, revision DESC);
CREATE UNIQUE INDEX IF NOT EXISTS idx_lessons_one_active
    ON lessons (scope_id, behavior_key) WHERE status = 'active';

CREATE TABLE IF NOT EXISTS feedback_events (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    scope_id          TEXT NOT NULL,
    event_id          TEXT NOT NULL DEFAULT '',
    turn_id           TEXT NOT NULL DEFAULT '',
    actor_id          TEXT NOT NULL DEFAULT '',
    lesson_refs_json  TEXT NOT NULL DEFAULT '[]',
    observed_ops_json TEXT NOT NULL DEFAULT '[]',
    signal_kind       TEXT NOT NULL,
    signal_note       TEXT NOT NULL DEFAULT '',
    attribution       TEXT NOT NULL DEFAULT '',
    reviewed          INTEGER NOT NULL DEFAULT 0,
    created_at        REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_feedback_scope_time
    ON feedback_events (scope_id, created_at DESC);

CREATE TABLE IF NOT EXISTS eval_runs (
    run_id            TEXT PRIMARY KEY,
    suite_name        TEXT NOT NULL,
    split             TEXT NOT NULL,
    baseline_ref      TEXT NOT NULL DEFAULT 'baseline',
    candidate_ref     TEXT NOT NULL DEFAULT '',
    fingerprint_json  TEXT NOT NULL DEFAULT '{}',
    l0_passed         INTEGER NOT NULL DEFAULT 0,
    metrics_json      TEXT NOT NULL DEFAULT '{}',
    deltas_json       TEXT NOT NULL DEFAULT '{}',
    gate_decision     TEXT NOT NULL DEFAULT 'pending',
    gate_reasons_json TEXT NOT NULL DEFAULT '[]',
    decision_by       TEXT NOT NULL DEFAULT '',
    decision_note     TEXT NOT NULL DEFAULT '',
    created_at        REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_eval_runs_time
    ON eval_runs (created_at DESC);

CREATE TABLE IF NOT EXISTS evolution_drafts (
    draft_id               TEXT PRIMARY KEY,
    fingerprint            TEXT NOT NULL,
    scope_id               TEXT NOT NULL DEFAULT '',
    classification         TEXT NOT NULL,
    risk_tier              TEXT NOT NULL DEFAULT 'tier2',
    title                  TEXT NOT NULL,
    summary                TEXT NOT NULL,
    root_cause_hypothesis  TEXT NOT NULL DEFAULT '',
    repro_steps            TEXT NOT NULL DEFAULT '',
    expected_behavior      TEXT NOT NULL DEFAULT '',
    actual_behavior        TEXT NOT NULL DEFAULT '',
    suspected_files_json   TEXT NOT NULL DEFAULT '[]',
    suggested_test         TEXT NOT NULL DEFAULT '',
    source_signal_ids_json TEXT NOT NULL DEFAULT '[]',
    source_turn_refs_json  TEXT NOT NULL DEFAULT '[]',
    signal_count           INTEGER NOT NULL DEFAULT 1,
    status                 TEXT NOT NULL DEFAULT 'pending_review',
    github_issue_number    INTEGER NOT NULL DEFAULT 0,
    github_issue_url       TEXT NOT NULL DEFAULT '',
    github_pr_number       INTEGER NOT NULL DEFAULT 0,
    github_pr_url          TEXT NOT NULL DEFAULT '',
    reviewer_note          TEXT NOT NULL DEFAULT '',
    created_at             REAL NOT NULL,
    updated_at             REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_evolution_drafts_status_time
    ON evolution_drafts (status, created_at DESC);

CREATE TABLE IF NOT EXISTS sticker_index (
    sticker_id      TEXT PRIMARY KEY,
    pack            TEXT NOT NULL,
    rel_path        TEXT NOT NULL UNIQUE,
    emotion_tags    TEXT NOT NULL DEFAULT '[]',
    caption         TEXT NOT NULL DEFAULT '',
    created_at      REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_sticker_index_pack
    ON sticker_index (pack);

CREATE TABLE IF NOT EXISTS sticker_usage (
    sticker_id      TEXT NOT NULL,
    scope_id        TEXT NOT NULL,
    usage_count     INTEGER NOT NULL DEFAULT 0,
    last_used_at    REAL NOT NULL DEFAULT 0,
    PRIMARY KEY (sticker_id, scope_id)
);

CREATE TABLE IF NOT EXISTS episode_summaries (
    id                      INTEGER PRIMARY KEY AUTOINCREMENT,
    scope_id                TEXT NOT NULL,
    period_start            REAL NOT NULL,
    period_end              REAL NOT NULL,
    summary                 TEXT NOT NULL,
    source_event_ids_json   TEXT NOT NULL DEFAULT '[]',
    created_at              REAL NOT NULL,
    updated_at              REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_episode_scope_period
    ON episode_summaries (scope_id, period_end DESC);

CREATE TABLE IF NOT EXISTS member_profiles (
    scope_id                TEXT NOT NULL,
    subject_id              TEXT NOT NULL,
    display_name            TEXT NOT NULL DEFAULT '',
    profile_text            TEXT NOT NULL DEFAULT '',
    familiarity             INTEGER NOT NULL DEFAULT 1,
    source_event_ids_json   TEXT NOT NULL DEFAULT '[]',
    updated_at              REAL NOT NULL,
    PRIMARY KEY (scope_id, subject_id)
);

CREATE TABLE IF NOT EXISTS expression_styles (
    id                      INTEGER PRIMARY KEY AUTOINCREMENT,
    scope_id                TEXT NOT NULL,
    situation               TEXT NOT NULL,
    style                   TEXT NOT NULL,
    source_event_ids_json   TEXT NOT NULL DEFAULT '[]',
    created_at              REAL NOT NULL,
    updated_at              REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_expression_scope_updated
    ON expression_styles (scope_id, updated_at DESC);

CREATE TABLE IF NOT EXISTS consolidation_watermarks (
    scope_id                TEXT PRIMARY KEY,
    last_message_id         INTEGER NOT NULL DEFAULT 0,
    updated_at              REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS diagnosis_watermarks (
    scope_id                TEXT PRIMARY KEY,
    last_message_id         INTEGER NOT NULL DEFAULT 0,
    updated_at              REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS derived_sources (
    scope_id                TEXT NOT NULL,
    asset_type              TEXT NOT NULL,
    asset_id                TEXT NOT NULL,
    source_event_id         TEXT NOT NULL,
    PRIMARY KEY (scope_id, asset_type, asset_id, source_event_id)
);
CREATE INDEX IF NOT EXISTS idx_derived_scope_source
    ON derived_sources (scope_id, source_event_id);
"""


class Database:
    """Thread-safe single SQLite WAL connection with explicit atomic transactions."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            str(db_path),
            check_same_thread=False,
            isolation_level=None,  # Explicit BEGIN / COMMIT / ROLLBACK
            timeout=30.0,
        )
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute("PRAGMA foreign_keys=ON;")
            self._conn.executescript(SCHEMA_SQL)
            # Safe idempotent migrations for existing databases
            gs_cols = {
                str(r["name"])
                for r in self._conn.execute("PRAGMA table_info(group_settings)").fetchall()
            }
            if "free_reply" not in gs_cols:
                self._conn.execute(
                    "ALTER TABLE group_settings ADD COLUMN free_reply INTEGER NOT NULL DEFAULT 0"
                )
            if "proactive_enabled" not in gs_cols:
                self._conn.execute(
                    "ALTER TABLE group_settings ADD COLUMN proactive_enabled INTEGER NOT NULL DEFAULT 0"
                )

            km_cols = {
                str(r["name"])
                for r in self._conn.execute("PRAGMA table_info(known_members)").fetchall()
            }
            if "aliases_json" not in km_cols:
                self._conn.execute(
                    "ALTER TABLE known_members ADD COLUMN aliases_json TEXT NOT NULL DEFAULT '[]'"
                )

            ed_cols = {
                str(r["name"])
                for r in self._conn.execute("PRAGMA table_info(evolution_drafts)").fetchall()
            }
            if "source_turn_refs_json" not in ed_cols:
                self._conn.execute(
                    "ALTER TABLE evolution_drafts ADD COLUMN source_turn_refs_json TEXT NOT NULL DEFAULT '[]'"
                )
                ed_cols.add("source_turn_refs_json")
            if "scope_id" not in ed_cols:
                self._rebuild_evolution_drafts_with_scope()
            # Drafts are owned by one scope so identical fingerprints from different
            # groups can never merge their source ids/turn refs across scopes.
            self._conn.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS idx_evolution_drafts_scope_fp "
                "ON evolution_drafts (scope_id, fingerprint)"
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_evolution_drafts_status_time "
                "ON evolution_drafts (status, created_at DESC)"
            )
            self._migrate_canonical_tool_names()

    def _rebuild_evolution_drafts_with_scope(self) -> None:
        """Idempotently add scope ownership and replace UNIQUE(fingerprint) with (scope_id, fingerprint).

        SQLite cannot drop a UNIQUE column constraint in place, so the table is rebuilt
        inside one transaction. Existing drafts become unscoped (''), preserving the
        previous global-dedup behavior for rows created through the admin API.
        """
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            self._conn.execute("ALTER TABLE evolution_drafts RENAME TO evolution_drafts_legacy")
            self._conn.execute(
                """
                CREATE TABLE evolution_drafts (
                    draft_id               TEXT PRIMARY KEY,
                    fingerprint            TEXT NOT NULL,
                    scope_id               TEXT NOT NULL DEFAULT '',
                    classification         TEXT NOT NULL,
                    risk_tier              TEXT NOT NULL DEFAULT 'tier2',
                    title                  TEXT NOT NULL,
                    summary                TEXT NOT NULL,
                    root_cause_hypothesis  TEXT NOT NULL DEFAULT '',
                    repro_steps            TEXT NOT NULL DEFAULT '',
                    expected_behavior      TEXT NOT NULL DEFAULT '',
                    actual_behavior        TEXT NOT NULL DEFAULT '',
                    suspected_files_json   TEXT NOT NULL DEFAULT '[]',
                    suggested_test         TEXT NOT NULL DEFAULT '',
                    source_signal_ids_json TEXT NOT NULL DEFAULT '[]',
                    source_turn_refs_json  TEXT NOT NULL DEFAULT '[]',
                    signal_count           INTEGER NOT NULL DEFAULT 1,
                    status                 TEXT NOT NULL DEFAULT 'pending_review',
                    github_issue_number    INTEGER NOT NULL DEFAULT 0,
                    github_issue_url       TEXT NOT NULL DEFAULT '',
                    github_pr_number       INTEGER NOT NULL DEFAULT 0,
                    github_pr_url          TEXT NOT NULL DEFAULT '',
                    reviewer_note          TEXT NOT NULL DEFAULT '',
                    created_at             REAL NOT NULL,
                    updated_at             REAL NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                INSERT INTO evolution_drafts (
                    draft_id, fingerprint, scope_id, classification, risk_tier,
                    title, summary, root_cause_hypothesis, repro_steps,
                    expected_behavior, actual_behavior, suspected_files_json,
                    suggested_test, source_signal_ids_json, source_turn_refs_json,
                    signal_count, status, github_issue_number, github_issue_url,
                    github_pr_number, github_pr_url, reviewer_note, created_at, updated_at
                )
                SELECT
                    draft_id, fingerprint, '', classification, risk_tier,
                    title, summary, root_cause_hypothesis, repro_steps,
                    expected_behavior, actual_behavior, suspected_files_json,
                    suggested_test, source_signal_ids_json, source_turn_refs_json,
                    signal_count, status, github_issue_number, github_issue_url,
                    github_pr_number, github_pr_url, reviewer_note, created_at, updated_at
                FROM evolution_drafts_legacy
                """
            )
            self._conn.execute("DROP TABLE evolution_drafts_legacy")
            self._conn.execute("COMMIT")
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    def _migrate_canonical_tool_names(self) -> None:
        """Idempotently migrate retired tool names to canonical 8-verb names across persisted tables."""
        import json as _json

        rename_map = {
            "save_self_preference": "memory",
            "list_memories": "memory",
            "remember_member": "memory",
            "remember_group": "memory",
            "add_reminder": "reminder",
            "list_reminders": "reminder",
            "delete_reminder": "reminder",
            "url_summary": "read_url",
            "summarize_recent_share": "read_url",
            "list_stickers": "send_sticker",
        }
        # 1. group_settings.disabled_tools_json
        rows = self._conn.execute(
            "SELECT scope_id, disabled_tools_json FROM group_settings WHERE disabled_tools_json != '[]'"
        ).fetchall()
        for r in rows:
            try:
                items = _json.loads(str(r["disabled_tools_json"] or "[]"))
            except Exception:
                continue
            if not isinstance(items, list):
                continue
            mapped = sorted({rename_map.get(str(x), str(x)) for x in items if x})
            new_json = _json.dumps(mapped, ensure_ascii=False)
            if new_json != str(r["disabled_tools_json"]):
                self._conn.execute(
                    "UPDATE group_settings SET disabled_tools_json = ? WHERE scope_id = ?",
                    (new_json, str(r["scope_id"])),
                )
        # 2. member_grants (tool:<legacy> -> tool:<canonical>)
        g_rows = self._conn.execute(
            "SELECT scope_id, user_id, capability, granted_by, created_at FROM member_grants WHERE capability LIKE 'tool:%'"
        ).fetchall()
        for gr in g_rows:
            cap = str(gr["capability"])
            tname = cap[5:]
            if tname in rename_map:
                new_cap = f"tool:{rename_map[tname]}"
                self._conn.execute(
                    "INSERT OR IGNORE INTO member_grants (scope_id, user_id, capability, granted_by, created_at) VALUES (?, ?, ?, ?, ?)",
                    (str(gr["scope_id"]), str(gr["user_id"]), new_cap, str(gr["granted_by"]), float(gr["created_at"])),
                )
                self._conn.execute(
                    "DELETE FROM member_grants WHERE scope_id = ? AND user_id = ? AND capability = ?",
                    (str(gr["scope_id"]), str(gr["user_id"]), cap),
                )
        # 3. lessons.tool_name
        for old_name, new_name in rename_map.items():
            self._conn.execute(
                "UPDATE lessons SET tool_name = ? WHERE tool_name = ?",
                (new_name, old_name),
            )

            ie_cols = {
                str(r["name"])
                for r in self._conn.execute("PRAGMA table_info(inbound_events)").fetchall()
            }
            ie_migrations = (
                ("account_id", "TEXT NOT NULL DEFAULT ''"),
                ("server_msg_id", "TEXT NOT NULL DEFAULT ''"),
                ("source_time", "REAL NOT NULL DEFAULT 0"),
                ("ingest_mode", "TEXT NOT NULL DEFAULT 'live'"),
                ("raw_msg_type", "TEXT NOT NULL DEFAULT 'legacy_text'"),
                ("raw_payload", "TEXT NOT NULL DEFAULT ''"),
                ("parse_status", "TEXT NOT NULL DEFAULT 'ok'"),
                ("parser_version", "INTEGER NOT NULL DEFAULT 1"),
            )
            for col_name, col_def in ie_migrations:
                if col_name not in ie_cols:
                    self._conn.execute(
                        f"ALTER TABLE inbound_events ADD COLUMN {col_name} {col_def}"
                    )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_inbound_scope_svrid ON inbound_events (scope_id, server_msg_id)"
            )

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Acquire lock and run an atomic IMMEDIATE SQLite transaction."""
        with self._lock:
            in_tx = self._conn.in_transaction
            if not in_tx:
                self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield self._conn
                if not in_tx:
                    self._conn.execute("COMMIT")
            except Exception:
                if not in_tx and self._conn.in_transaction:
                    self._conn.execute("ROLLBACK")
                raise

    @contextmanager
    def read(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            yield self._conn

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def now(self) -> float:
        return time.time()
