"""Bounded, scope-isolated hot-memory projection for prompt injection.

This module owns all knowledge of the hippocampus asset tables. `context.py` stays
feature-agnostic and only renders the returned `ContextSection`.
"""

from __future__ import annotations

import json
from typing import Any, Sequence

from wechat_agent.memory.context import ContextSection
from wechat_agent.memory.redaction import collect_scope_runtime_names, redact_text
from wechat_agent.memory.service import prompt_exclusions
from wechat_agent.storage.db import Database

HOT_MEMORY_SECTION_ID = "hot_memory"
HOT_MEMORY_MAX_CHARS = 260
_MAX_PROFILE_CHARS = 120
_MAX_EPISODE_CHARS = 120
_MAX_STYLE_CHARS = 60


def _clip(text: str, limit: int) -> str:
    clean = " ".join(str(text or "").replace("<", "").replace(">", "").split()).strip()
    return clean[:limit].strip()


def _safe(text: Any, limit: int, runtime_names: Sequence[str]) -> str:
    return _clip(redact_text(text, runtime_names=runtime_names), limit)


def _first_sentence(text: Any, limit: int, runtime_names: Sequence[str]) -> str:
    clean = _safe(text, limit + 40, runtime_names)
    for sep in ("。", "！", "？", "；", ".", "!", "?", ";"):
        idx = clean.find(sep)
        if 0 <= idx < limit:
            return clean[: idx + 1]
    return clean[:limit].strip()


def _source_ids(raw: Any) -> list[str] | None:
    try:
        parsed = json.loads(str(raw or "[]"))
    except Exception:
        return None
    if not isinstance(parsed, list):
        return None
    return [str(item) for item in parsed]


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

    Every query is bound to `scope_id`, and any asset whose sources intersect this scope's
    `forgotten_sources` is excluded even if a stale derived row survived. Returns `None`
    when this scope has no usable profile/episode/style data.
    """
    if not str(scope_id or "").strip():
        return None
    runtime_names = collect_scope_runtime_names(db, scope_id)
    with db.read() as conn:
        forgotten = {
            str(r["source_event_id"])
            for r in conn.execute(
                "SELECT source_event_id FROM forgotten_sources WHERE scope_id = ?",
                (scope_id,),
            ).fetchall()
        }
        profile = conn.execute(
            """
            SELECT display_name, profile_text, source_event_ids_json
            FROM member_profiles
            WHERE scope_id = ? AND subject_id = ?
            LIMIT 1
            """,
            (scope_id, subject_id),
        ).fetchone()
        episodes = conn.execute(
            """
            SELECT summary, source_event_ids_json FROM episode_summaries
            WHERE scope_id = ?
            ORDER BY period_end DESC, id DESC
            LIMIT 4
            """,
            (scope_id,),
        ).fetchall()
        excluded_styles = prompt_exclusions(conn, scope_id, "styles")
        styles = conn.execute(
            """
            SELECT id, situation, style, source_event_ids_json, updated_at
            FROM expression_styles
            WHERE scope_id = ?
            ORDER BY updated_at DESC, id DESC
            LIMIT 50
            """,
            (scope_id,),
        ).fetchall()

    def fresh(raw_sources: Any) -> bool:
        ids = _source_ids(raw_sources)
        if ids is None:
            # Malformed provenance is treated as unsafe rather than trusting it.
            return False
        return not forgotten.intersection(ids)

    parts: list[str] = []
    if profile is not None and fresh(profile["source_event_ids_json"]):
        text = _first_sentence(profile["profile_text"], _MAX_PROFILE_CHARS, runtime_names)
        if text:
            name = _safe(profile["display_name"], 40, runtime_names) or "当前发言人"
            parts.append(f"{name}：{text}")

    episode_texts: list[str] = []
    for row in episodes:
        if not fresh(row["source_event_ids_json"]):
            continue
        summary = _first_sentence(row["summary"], _MAX_EPISODE_CHARS, runtime_names)
        if summary:
            episode_texts.append(summary)
        if len(episode_texts) >= 2:
            break
    if episode_texts:
        parts.append("近期：" + "；".join(episode_texts))

    query = redact_text(current_text, runtime_names=runtime_names)
    ranked: list[tuple[int, str, str]] = []
    for row in styles:
        if str(row["id"]) in excluded_styles or not fresh(row["source_event_ids_json"]):
            continue
        situation = _safe(row["situation"], 40, runtime_names)
        style = _safe(row["style"], _MAX_STYLE_CHARS, runtime_names)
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
    content = redact_text(content, runtime_names=runtime_names)
    if len(content) > budget:
        content = content[:budget].rstrip()
    return ContextSection(
        section_id=HOT_MEMORY_SECTION_ID,
        priority=65,
        trust="untrusted_user",
        content=content,
        max_chars=budget,
    )
