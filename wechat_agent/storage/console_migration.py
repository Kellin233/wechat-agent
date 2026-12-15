"""One-time import of the former console database. Never copy grants or replay its queue."""
from contextlib import closing
from pathlib import Path
import sqlite3
import time

from .db import Database

MARK = "migration:console:v1"


def snapshot(path, dest):
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as src:
        with closing(sqlite3.connect(dest)) as out:
            src.backup(out)


def open_shared(target: Path, legacy: Path, account: str) -> Database:
    target, legacy = target.resolve(), legacy.resolve()
    if not legacy.is_file() or target == legacy:
        return Database(target)
    if target.exists():
        with closing(sqlite3.connect(target.as_uri() + "?mode=ro", uri=True)) as c:
            if c.execute("SELECT 1 FROM sqlite_master WHERE name='kv_state'").fetchone() and c.execute(
                    "SELECT 1 FROM kv_state WHERE key=?", (MARK,)).fetchone():
                return Database(target)
    folder = legacy.parent / "backups" / str(time.time_ns())
    folder.mkdir(parents=True)
    snapshot(legacy, folder / "console.db")
    if target.exists():
        snapshot(target, folder / "original.db")
    db = Database(target)
    try:
        with db.transaction() as c:
            c.execute("ATTACH DATABASE ? AS old", (str(folder / "console.db"),))
            if not c.execute("SELECT 1 FROM kv_state WHERE key=?", (MARK,)).fetchone():
                merge(c, account)
                c.execute("INSERT INTO kv_state VALUES(?,?,?)", (MARK, "true", time.time()))
        with db.read() as c:
            c.execute("DETACH DATABASE old")
        return db
    except BaseException:
        db.close()
        raise


def merge(c, account):
    tables = {r[0] for r in c.execute("SELECT name FROM old.sqlite_master WHERE type='table'")}
    accounts = {account} if account else set()
    for schema in ("main", "old"):
        if schema == "old" and "inbound_events" not in tables:
            continue
        accounts.update(r[0] for r in c.execute(
            f"SELECT DISTINCT account_id FROM {schema}.inbound_events WHERE account_id<>''"))
    if len(accounts) > 1:
        raise ValueError("检测到不同微信账号，已停止合并，请为每个账号单独设置 AGENT_DATA_DIR")
    for name in ("scopes", "forgotten_sources", "inbound_events", "normalized_messages",
                 "turns", "memory_items", "group_messages", "known_members", "group_settings",
                 "group_quotes", "reminders", "api_usage", "budget_alerts", "outbound_commands",
                 "outbound_senders"):
        if name not in tables:
            continue
        source = {r[1] for r in c.execute(f"PRAGMA old.table_info({name})")}
        columns = [r[1] for r in c.execute(f"PRAGMA main.table_info({name})")
                   if r[1] in source and r[1] != "id"]
        fields = ",".join(columns)
        values = list(columns)
        where = "1"
        if name == "outbound_commands":
            values[columns.index("status")] = "CASE WHEN status IN ('pending','inflight') THEN 'failed' ELSE status END"
            values[columns.index("last_error")] = "CASE WHEN status IN ('pending','inflight') THEN 'stale' ELSE last_error END"
        if name == "memory_items":
            where = """NOT EXISTS (SELECT 1 FROM forgotten_sources f WHERE f.scope_id=o.scope_id
                       AND f.source_event_id=o.source_event_id) AND NOT EXISTS
                       (SELECT 1 FROM memory_items m WHERE m.scope_id=o.scope_id AND m.subject_id=o.subject_id
                        AND m.content=o.content AND m.category=o.category)"""
        if name == "reminders":
            where = """NOT EXISTS (SELECT 1 FROM reminders m WHERE m.scope_id=o.scope_id
                        AND m.creator_id=o.creator_id AND m.content=o.content AND m.trigger_at=o.trigger_at)"""
        conflict = ("DO UPDATE SET persona=excluded.persona WHERE excluded.persona<>''"
                    if name == "scopes" else "DO NOTHING")
        c.execute(f"INSERT INTO main.{name} ({fields}) SELECT {','.join(values)} FROM old.{name} o "
                  f"WHERE {where} ON CONFLICT {conflict}")
    if "kv_state" in tables:
        c.execute("INSERT OR REPLACE INTO kv_state SELECT * FROM old.kv_state WHERE key LIKE 'voice:%'")
