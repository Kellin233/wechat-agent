"""Bounded, scope-isolated hot-memory projection for prompt injection.

This module owns all knowledge of the hippocampus asset tables. `context.py` stays
feature-agnostic and only renders the returned `ContextSection`.
"""

from __future__ import annotations

from typing import Any

from wechat_agent.memory.context import ContextSection
from wechat_agent.storage.db import Database

HOT_MEMORY_SECTION_ID = "hot_memory"
HOT_MEMORY_MAX_CHARS = 260
_MAX_PROFILE_CHARS = 120
_MAX_EPISODE_CHARS = 120
_MAX_STYLE_CHARS = 60


def _clip(text: str, limit: int) -> str:
    clean = " ".join(str(text or "").replace("<", "").replace(">", "").split()).strip()
    return clean[:limit].strip()


def _first_sentence(text: str, limit: int) -> str:
    clean = _clip(text, limit + 40)
    for sep in ("。", "！", "？", "；", ".", "!", "?", ";"):
        idx = clean.find(sep)
        if 0 <= idx < limit:
            return clean[: idx + 1]
    return clean[:limit].strip()


def _score(text: str, query: str) -> int:
    if not text or not query:
        return 0
    if text in query:
        return 100 + len(text)
    return len(set(text) & set(query))


def build_hot_memory_section(
    db: Database,
    scope_id: str,
    subject_id: str,
    current_text: str,
    *,
    max_chars: int = HOT_MEMORY_MAX_CHARS,
) -> ContextSection | None:
    """Build a small untrusted reference section for the current speaker.

    Every query is bound to `scope_id`. Returns `None` when this scope has no usable
    profile/episode/style data, so empty scopes add zero prompt overhead.
    """
    if not str(scope_id or "").strip():
        return None
    with db.read() as conn:
        profile = conn.execute(
            """
            SELECT display_name, profile_text
            FROM member_profiles
            WHERE scope_id = ? AND subject_id = ?
            LIMIT 1
            """,
            (scope_id, subject_id),
        ).fetchone()
        episodes = conn.execute(
            """
            SELECT summary FROM episode_summaries
            WHERE scope_id = ?
            ORDER BY period_end DESC, id DESC
            LIMIT 2
            """,
            (scope_id,),
        ).fetchall()
        styles = conn.execute(
            """
            SELECT situation, style, updated_at FROM expression_styles
            WHERE scope_id = ?
            ORDER BY updated_at DESC, id DESC
            LIMIT 20
            """,
            (scope_id,),
        ).fetchall()

    parts: list[str] = []
    if profile is not None:
        text = _first_sentence(str(profile["profile_text"] or ""), _MAX_PROFILE_CHARS)
        if text:
            name = _clip(str(profile["display_name"] or ""), 40) or "当前发言人"
            parts.append(f"{name}：{text}")

    episode_texts: list[str] = []
    for row in episodes:
        summary = _first_sentence(str(row["summary"] or ""), _MAX_EPISODE_CHARS)
        if summary:
            episode_texts.append(summary)
    if episode_texts:
        parts.append("近期：" + "；".join(episode_texts))

    query = str(current_text or "")
    ranked: list[tuple[int, str, str]] = []
    for row in styles:
        situation = _clip(str(row["situation"] or ""), 40)
        style = _clip(str(row["style"] or ""), _MAX_STYLE_CHARS)
        if not situation or not style:
            continue
        ranked.append((_score(situation, query), situation, style))
    ranked.sort(key=lambda item: item[0], reverse=True)
    chosen = ranked[:2]
    if chosen:
        parts.append("群风格：" + "；".join(f"{s}→{st}" for _, s, st in chosen))

    if not parts:
        return None
    content = "｜".join(parts)
    budget = max(1, int(max_chars))
    if len(content) > budget:
        content = content[:budget].rstrip()
    return ContextSection(
        section_id=HOT_MEMORY_SECTION_ID,
        priority=65,
        trust="untrusted_user",
        content=content,
        max_chars=budget,
    )
