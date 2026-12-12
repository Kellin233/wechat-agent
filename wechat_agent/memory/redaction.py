"""Deterministic, scope-bound redaction shared by consolidation and hot context.

Reuses the project-wide scrubber in `rsi.diagnosis` (API keys, wxid, @chatroom, Tailscale
IPs) and adds phone / generic IPv4 coverage. Runtime display names are collected per scope
only, so one group's nicknames can never be substituted into another group's prompt.
"""

from __future__ import annotations

import json
import re
from typing import Any, Sequence

from wechat_agent.rsi.diagnosis import scrub_sensitive_text
from wechat_agent.storage.db import Database

_PHONE_RE = re.compile(r"(?<!\d)(?:\+?86[- ]?)?1[3-9]\d{9}(?!\d)")
_IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")


def collect_scope_runtime_names(db: Database, scope_id: str) -> list[str]:
    """Collect real display names/aliases/group name for one scope only."""
    names: set[str] = set()
    with db.read() as conn:
        for row in conn.execute(
            "SELECT display_name, aliases_json FROM known_members WHERE scope_id = ?",
            (scope_id,),
        ).fetchall():
            display = str(row["display_name"] or "").strip()
            if len(display) >= 2:
                names.add(display)
            try:
                aliases = json.loads(str(row["aliases_json"] or "[]"))
            except Exception:
                aliases = []
            if isinstance(aliases, list):
                for alias in aliases:
                    clean = str(alias or "").strip()
                    if len(clean) >= 2:
                        names.add(clean)
        scope_row = conn.execute(
            "SELECT display_name FROM scopes WHERE scope_id = ?", (scope_id,)
        ).fetchone()
        if scope_row is not None:
            group_name = str(scope_row["display_name"] or "").strip()
            if len(group_name) >= 2:
                names.add(group_name)
    return sorted(names, key=len, reverse=True)


def redact_text(text: Any, *, runtime_names: Sequence[str] = ()) -> str:
    """Scrub secrets/identifiers deterministically before prompting or persisting."""
    out = scrub_sensitive_text(str(text or ""), runtime_names=runtime_names)
    out = _PHONE_RE.sub("[REDACTED_PHONE]", out)
    out = _IPV4_RE.sub("[REDACTED_IP]", out)
    return out
