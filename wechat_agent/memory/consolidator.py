"""Offline, scope-isolated hippocampus consolidation for episodes, profiles, and styles.

Design invariants:
- Every read/write is keyed by one `scope_id`; cross-group aggregation is impossible.
- Prompt transcripts are locally anonymized (UserA/UserB/Bot) and never contain account,
  group, secret, or internal-IP identifiers.
- Invalid/exception/timeout LLM output is fail-closed: no assets, no watermark advance.
- Assets referencing a tombstoned source event are never (re)written.
"""

from __future__ import annotations

import json
import time
from typing import Any, Sequence

from wechat_agent.providers.base import LLMProvider
from wechat_agent.storage.db import Database

ASSET_EPISODE = "episode"
ASSET_PROFILE = "profile"
ASSET_STYLE = "style"

CONSOLIDATION_INSTRUCTIONS = """\
你是离线记忆沉淀器。你会收到一段已经匿名化的群聊记录（UserA/UserB... 为匿名发言人，Bot 为机器人，
方括号内为内部事件号）。只提炼长期有价值的信息，绝不臆造。

严格只输出一个 JSON 对象（不要 Markdown、不要额外解释）：
{
  "episode": {"summary": "本段事件的中文摘要", "source_event_ids": ["事件号"]},
  "profiles": [{"subject": "UserA", "display_name": "匿名称呼", "profile_text": "一句话画像", "familiarity": 1, "source_event_ids": ["事件号"]}],
  "styles": [{"situation": "情境", "style": "本群表达风格", "source_event_ids": ["事件号"]}]
}

规则：
1. source_event_ids 只能从记录中方括号内的事件号里选择，禁止编造。
2. 不要输出真实账号、群号、密钥、IP 或任何记录之外的信息。
3. 没有可靠内容时，对应字段用 null 或空数组；不要为了凑数而编造。
"""

_MAX_LINE_CHARS = 300
_MAX_SUMMARY_CHARS = 1000
_MAX_PROFILE_CHARS = 300
_MAX_STYLE_CHARS = 300


def _strip_fence(text: str) -> str:
    s = (text or "").strip()
    if s.startswith("```"):
        s = s.strip("`").strip()
        if s.lower().startswith("json"):
            s = s[4:].strip()
    return s


def _watermark(db: Database, scope_id: str) -> int:
    with db.read() as conn:
        row = conn.execute(
            "SELECT last_message_id FROM consolidation_watermarks WHERE scope_id = ?",
            (scope_id,),
        ).fetchone()
    return int(row["last_message_id"]) if row else 0


def _load_batch(db: Database, scope_id: str, after_id: int, limit: int) -> list[dict[str, Any]]:
    with db.read() as conn:
        rows = conn.execute(
            """
            SELECT id, event_id, sender_id, is_bot, content, source_time, created_at
            FROM normalized_messages
            WHERE scope_id = ?
              AND id > ?
              AND event_id NOT IN (
                  SELECT source_event_id FROM forgotten_sources WHERE scope_id = ?
              )
            ORDER BY id ASC
            LIMIT ?
            """,
            (scope_id, int(after_id), scope_id, int(limit)),
        ).fetchall()
    return [dict(r) for r in rows]


def _user_label(index: int) -> str:
    if index < 26:
        return f"User{chr(ord('A') + index)}"
    return f"User{index + 1}"


def _build_transcript(
    rows: Sequence[dict[str, Any]], max_chars: int
) -> tuple[str, dict[str, str], list[dict[str, Any]]]:
    """Return `(transcript, anonymous_label -> subject_id, rows actually sent)`."""
    mapping: dict[str, str] = {}
    lines: list[str] = []
    used: list[dict[str, Any]] = []
    total = 0
    for row in rows:
        if int(row.get("is_bot") or 0) == 1:
            label = "Bot"
        else:
            sender_id = str(row.get("sender_id") or "")
            if sender_id not in mapping:
                mapping[_user_label(len(mapping))] = sender_id
            label = next(k for k, v in mapping.items() if v == sender_id)
        content = " ".join(
            str(row.get("content") or "").replace("<", "").replace(">", "").split()
        ).strip()
        if not content:
            # Nothing to send for this row, but it is safely processed (watermark may advance).
            used.append(row)
            continue
        line = f"[{row['event_id']}] {label}: {content[:_MAX_LINE_CHARS]}"
        remaining = max_chars - total
        if remaining <= 0:
            break
        if len(line) > remaining:
            line = line[:remaining].rstrip()
        if line:
            lines.append(line)
            total += len(line) + 1
            used.append(row)
        if total >= max_chars:
            break
    return "\n".join(lines), mapping, used


def _clean_sources(raw: Any, valid_ids: set[str]) -> list[str]:
    if isinstance(raw, str):
        raw = [raw]
    if not isinstance(raw, list):
        return []
    out: list[str] = []
    for item in raw:
        sid = str(item)
        if sid in valid_ids and sid not in out:
            out.append(sid)
    return out


def _clean_text(raw: Any, max_chars: int) -> str:
    return " ".join(str(raw or "").replace("<", "").replace(">", "").split()).strip()[:max_chars]


def _link_sources(
    conn: Any, scope_id: str, asset_type: str, asset_id: str, sources: Sequence[str]
) -> None:
    for event_id in sources:
        conn.execute(
            """
            INSERT OR IGNORE INTO derived_sources
                (scope_id, asset_type, asset_id, source_event_id)
            VALUES (?, ?, ?, ?)
            """,
            (scope_id, asset_type, asset_id, event_id),
        )


def run_memory_consolidation(
    db: Database,
    provider: LLMProvider,
    scope_id: str,
    *,
    max_messages: int = 200,
    max_chars: int = 12000,
    timeout_s: float = 60.0,
) -> dict[str, Any]:
    """Consolidate one scope's unread Silver messages into long-term assets.

    Returns a JSON-safe summary. On any LLM/parse failure the watermark is untouched and
    no assets are written, so the next invocation retries the same batch.
    """
    current_wm = _watermark(db, scope_id)
    rows = _load_batch(db, scope_id, current_wm, max(1, int(max_messages)))
    if not rows:
        return {
            "ok": True,
            "processed": 0,
            "llm_calls": 0,
            "watermark": current_wm,
            "episodes": 0,
            "profiles": 0,
            "styles": 0,
        }

    transcript, label_to_subject, used_rows = _build_transcript(
        rows, max(200, int(max_chars))
    )
    if not used_rows:
        return {
            "ok": True,
            "processed": 0,
            "llm_calls": 0,
            "watermark": current_wm,
            "episodes": 0,
            "profiles": 0,
            "styles": 0,
        }

    user_prompt = (
        "以下为本群一段已匿名化的聊天记录：\n"
        f"{transcript if transcript else '(本批消息无文本内容)'}\n\n"
        "请严格按约定 JSON 输出长期记忆。"
    )
    try:
        resp = provider.chat(
            instructions=CONSOLIDATION_INSTRUCTIONS,
            messages=[{"role": "user", "content": user_prompt}],
            tools=(),
            timeout_s=timeout_s,
            session_key=f"consolidation:{scope_id}",
        )
    except Exception as exc:  # noqa: BLE001 - fail closed on provider timeout/error
        return {
            "ok": False,
            "reason": f"provider_error:{type(exc).__name__}",
            "processed": len(used_rows),
            "llm_calls": 1,
            "watermark": current_wm,
            "episodes": 0,
            "profiles": 0,
            "styles": 0,
        }

    try:
        payload = json.loads(_strip_fence(resp.content))
        if not isinstance(payload, dict):
            raise ValueError("payload is not an object")
    except Exception:
        return {
            "ok": False,
            "reason": "invalid_json",
            "processed": len(used_rows),
            "llm_calls": 1,
            "watermark": current_wm,
            "episodes": 0,
            "profiles": 0,
            "styles": 0,
        }

    batch_event_ids = {str(r["event_id"]) for r in used_rows}
    with db.read() as conn:
        forgotten_rows = conn.execute(
            "SELECT source_event_id FROM forgotten_sources WHERE scope_id = ?",
            (scope_id,),
        ).fetchall()
    forgotten = {str(r["source_event_id"]) for r in forgotten_rows}
    valid_ids = batch_event_ids - forgotten
    timestamps = [float(r.get("source_time") or r.get("created_at") or 0.0) for r in used_rows]
    period_start = min(timestamps) if timestamps else 0.0
    period_end = max(timestamps) if timestamps else 0.0
    max_processed_id = max(int(r["id"]) for r in used_rows)
    now = time.time()

    episodes = profiles = styles = 0
    try:
        with db.transaction() as conn:
            episode = payload.get("episode")
            if isinstance(episode, dict):
                summary = _clean_text(episode.get("summary"), _MAX_SUMMARY_CHARS)
                sources = _clean_sources(episode.get("source_event_ids"), valid_ids)
                if summary and sources:
                    cur = conn.execute(
                        """
                        INSERT INTO episode_summaries
                            (scope_id, period_start, period_end, summary,
                             source_event_ids_json, created_at, updated_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            scope_id,
                            period_start,
                            period_end,
                            summary,
                            json.dumps(sources, ensure_ascii=False),
                            now,
                            now,
                        ),
                    )
                    _link_sources(conn, scope_id, ASSET_EPISODE, str(cur.lastrowid), sources)
                    episodes += 1

            raw_profiles = payload.get("profiles")
            if isinstance(raw_profiles, list):
                for item in raw_profiles:
                    if not isinstance(item, dict):
                        continue
                    label = str(item.get("subject") or "").strip()
                    subject_id = label_to_subject.get(label)
                    profile_text = _clean_text(item.get("profile_text"), _MAX_PROFILE_CHARS)
                    sources = _clean_sources(item.get("source_event_ids"), valid_ids)
                    if not subject_id or not profile_text or not sources:
                        continue
                    display_name = _clean_text(item.get("display_name") or label, 40)
                    try:
                        familiarity = max(1, min(5, int(item.get("familiarity") or 1)))
                    except (TypeError, ValueError):
                        familiarity = 1
                    conn.execute(
                        """
                        INSERT INTO member_profiles
                            (scope_id, subject_id, display_name, profile_text,
                             familiarity, source_event_ids_json, updated_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(scope_id, subject_id) DO UPDATE SET
                            display_name = excluded.display_name,
                            profile_text = excluded.profile_text,
                            familiarity = MAX(member_profiles.familiarity, excluded.familiarity),
                            source_event_ids_json = excluded.source_event_ids_json,
                            updated_at = excluded.updated_at
                        """,
                        (
                            scope_id,
                            subject_id,
                            display_name,
                            profile_text,
                            familiarity,
                            json.dumps(sources, ensure_ascii=False),
                            now,
                        ),
                    )
                    _link_sources(conn, scope_id, ASSET_PROFILE, subject_id, sources)
                    profiles += 1

            raw_styles = payload.get("styles")
            if isinstance(raw_styles, list):
                for item in raw_styles:
                    if not isinstance(item, dict):
                        continue
                    situation = _clean_text(item.get("situation"), 120)
                    style = _clean_text(item.get("style"), _MAX_STYLE_CHARS)
                    sources = _clean_sources(item.get("source_event_ids"), valid_ids)
                    if not situation or not style or not sources:
                        continue
                    existing = conn.execute(
                        """
                        SELECT id FROM expression_styles
                        WHERE scope_id = ? AND situation = ? AND style = ?
                        ORDER BY id ASC LIMIT 1
                        """,
                        (scope_id, situation, style),
                    ).fetchone()
                    if existing is not None:
                        asset_id = str(int(existing["id"]))
                        conn.execute(
                            """
                            UPDATE expression_styles
                            SET source_event_ids_json = ?, updated_at = ?
                            WHERE id = ? AND scope_id = ?
                            """,
                            (json.dumps(sources, ensure_ascii=False), now, int(existing["id"]), scope_id),
                        )
                    else:
                        cur = conn.execute(
                            """
                            INSERT INTO expression_styles
                                (scope_id, situation, style, source_event_ids_json, created_at, updated_at)
                            VALUES (?, ?, ?, ?, ?, ?)
                            """,
                            (scope_id, situation, style, json.dumps(sources, ensure_ascii=False), now, now),
                        )
                        asset_id = str(cur.lastrowid)
                    _link_sources(conn, scope_id, ASSET_STYLE, asset_id, sources)
                    styles += 1

            conn.execute(
                """
                INSERT INTO consolidation_watermarks (scope_id, last_message_id, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(scope_id) DO UPDATE SET
                    last_message_id = excluded.last_message_id,
                    updated_at = excluded.updated_at
                """,
                (scope_id, max_processed_id, now),
            )
    except Exception as exc:  # noqa: BLE001 - rollback keeps assets/watermark consistent
        return {
            "ok": False,
            "reason": f"write_error:{type(exc).__name__}",
            "processed": len(used_rows),
            "llm_calls": 1,
            "watermark": current_wm,
            "episodes": 0,
            "profiles": 0,
            "styles": 0,
        }

    return {
        "ok": True,
        "processed": len(used_rows),
        "llm_calls": 1,
        "watermark": max_processed_id,
        "episodes": episodes,
        "profiles": profiles,
        "styles": styles,
    }
