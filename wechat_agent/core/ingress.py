"""Structured ingress identity & mention normalization (single source of truth).

Eliminates ad-hoc regex guessing on global nicknames by tracking the bot's
per-group nickname (`selfGroupNick` from heartbeat or `bot_group_nick` from
inbound events) alongside the global nickname and persona aliases.
"""

from __future__ import annotations

import re
import threading
from typing import Sequence

_BOT_NICK_SUFFIX_CHARS = frozenset("（([【-_|｜· ")

# Matches a standalone single `@<name>` message (with optional decorated suffix
# like `（升级中）` and WeChat's U+2005 four-per-em space) and zero trailing text.
_STANDALONE_SINGLE_AT_RE = re.compile(
    r"^@[^\s\u2005@]+(?:\s*[（(\[【][^）)\]】\n]{0,24}[）)\]】])?[\u2005\s]*$"
)


class BotIdentityRegistry:
    """Thread-safe per-scope registry of the bot's display names."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._global_nick: str = ""
        self._group_nicks: dict[str, str] = {}

    @property
    def global_nick(self) -> str:
        with self._lock:
            return self._global_nick

    @global_nick.setter
    def global_nick(self, value: str) -> None:
        cleaned = (value or "").strip()
        with self._lock:
            self._global_nick = cleaned

    def set_group_nick(self, scope_id: str, group_nick: str) -> None:
        cleaned = (group_nick or "").strip()
        if not scope_id or not cleaned:
            return
        with self._lock:
            self._group_nicks[scope_id] = cleaned

    def group_nick(self, scope_id: str) -> str:
        with self._lock:
            return self._group_nicks.get(scope_id, "")

    def names_for_scope(
        self,
        scope_id: str,
        *,
        persona_aliases: Sequence[str] = (),
        event_bot_group_nick: str = "",
    ) -> tuple[str, ...]:
        """Return deduplicated bot display names for `scope_id`, longest-first."""
        with self._lock:
            g_nick = (event_bot_group_nick or "").strip() or self._group_nicks.get(scope_id, "")
            if event_bot_group_nick and event_bot_group_nick.strip() and scope_id:
                self._group_nicks[scope_id] = event_bot_group_nick.strip()
            global_nick = self._global_nick

        raw_candidates = [g_nick, global_nick, *persona_aliases]
        seen: set[str] = set()
        unique: list[str] = []
        for item in raw_candidates:
            c = str(item or "").strip()
            if not c:
                continue
            low = c.lower()
            if low in seen:
                continue
            seen.add(low)
            unique.append(c)
        unique.sort(key=len, reverse=True)
        return tuple(unique)


def matches_bot_display_name(candidate: str, bot_names: Sequence[str] | set[str]) -> bool:
    """Match exact bot name (including per-group nick) or decorated nickname like `星际派蒙（升级中）`."""
    c = (candidate or "").strip().lower()
    if not c or not bot_names:
        return False
    norm_names = {str(n or "").strip().lower() for n in bot_names if str(n or "").strip()}
    if not norm_names:
        return False
    if c in norm_names:
        return True
    for base in norm_names:
        if len(base) >= 2 and c.startswith(base) and c[len(base)] in _BOT_NICK_SUFFIX_CHARS:
            return True
    return False


def strip_bot_mentions(
    text: str,
    *,
    bot_names: Sequence[str],
    mentioned: bool = False,
    mentioned_other_ids: Sequence[str] = (),
) -> str:
    """Strip bot `@mentions` cleanly without touching mentions of other group members.

    1. Strips longest-first `@<name>` (plus optional decorated group-nickname suffix such as
       `（升级中）` up to WeChat's U+2005 or whitespace separator) for every known bot name.
    2. Protocol-level empty-`@` fallback: if WeChat explicitly flagged `mentioned=True`,
       no other group member was resolved in `mentioned_other_ids`, and the remaining text
       is strictly a single standalone `@<unknown_renamed_nick>` with zero content after it,
       normalizes to `""` so bare `@` never leaks as fake user text even before a rename syncs.
    """
    s = (text or "").strip()
    if not s:
        return ""

    ordered = sorted(
        {str(n or "").strip() for n in bot_names if str(n or "").strip()},
        key=len,
        reverse=True,
    )
    for name in ordered:
        escaped = re.escape(name)
        s = re.sub(
            rf"@{escaped}(?:\s*[（(\[【][^）)\]】\n]{{0,24}}[）)\]】])?[^\s\u2005]*[\u2005\s]*",
            "",
            s,
        ).strip()

    if mentioned and s and not mentioned_other_ids and _STANDALONE_SINGLE_AT_RE.fullmatch(s):
        return ""

    return s
