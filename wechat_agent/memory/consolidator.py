"""Offline, scope-isolated hippocampus consolidation for episodes, profiles, and styles.

Design invariants:
- Every read/write is keyed by one `scope_id`; cross-group aggregation is impossible.
- Prompt transcripts are locally anonymized (UserA/UserB/Bot), event ids become local E1/E2
  labels, and all text passes deterministic redaction before prompting or persisting.
- Invalid/incomplete JSON, timeout, exception, concurrent /forget, or shutdown is fail-closed:
  no assets, no watermark advance.
"""

from __future__ import annotations

import json
import time
from typing import Any, Callable, Sequence

from wechat_agent.memory.redaction import collect_scope_runtime_names, redact_text
from wechat_agent.memory.service import prompt_exclusions
from wechat_agent.providers.base import LLMProvider
from wechat_agent.storage.db import Database

ASSET_EPISODE = "episode"
ASSET_PROFILE = "profile"
ASSET_STYLE = "style"

CONSOLIDATION_INSTRUCTIONS = """\
你是离线记忆沉淀器。你会收到一段已经匿名化的群聊记录（UserA/UserB... 为匿名发言人，Bot 为机器人，
方括号内为本地事件标签 E1/E2...）。只提炼长期有价值的信息，绝不臆造。

严格只输出一个 JSON 对象（不要 Markdown、不要额外解释），且必须包含 episode、profiles、styles 三个键：
{
  "episode": {"summary": "本段事件的中文摘要", "source_event_ids": ["E1"]},
  "profiles": [{"subject": "UserA", "display_name": "匿名称呼", "profile_text": "一句话累计画像", "familiarity": 1, "source_event_ids": ["E1"]}],
  "styles": [{"situation": "情境", "style": "本群表达风格", "source_event_ids": ["E1"]}]
}

规则：
1. source_event_ids 只能使用记录中方括号内的事件标签（如 E1），禁止编造或使用其他编号。
2. 不要输出真实账号、群号、密钥、IP、手机号或任何记录之外的信息。
3. profiles 的 profile_text 是累计画像：如果提供了已有画像，请在新画像中保留仍然有效的旧信息。
4. 没有可靠内容时，episode 用 null，profiles/styles 用空数组；不要为了凑数而编造。
5. Bot 的回复仅供理解对话，不能单凭它推断群友偏好、群内共识或表达习惯。
"""

_MAX_LINE_CHARS = 300
_MAX_SUMMARY_CHARS = 1000
_MAX_PROFILE_CHARS = 300
_MAX_STYLE_CHARS = 300


class _ForgottenSourceError(Exception):
    """A source was tombstoned while the LLM call was in flight; roll back this batch."""


class _StoppedError(Exception):
    """Shutdown started before the write transaction; roll back and let the next tick retry."""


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
        excluded = prompt_exclusions(conn, scope_id, "events")
        rows = conn.execute(
            """
            SELECT id, event_id, sender_id, is_bot, content, source_time, created_at
            FROM normalized_messages
            WHERE scope_id = ?
              AND id > ?
              AND event_id NOT IN (SELECT value FROM json_each(?))
              AND event_id NOT IN (
                  SELECT source_event_id FROM forgotten_sources WHERE scope_id = ?
              )
            ORDER BY id ASC
            LIMIT ?
            """,
            (scope_id, int(after_id), json.dumps(sorted(excluded)), scope_id, int(limit)),
        ).fetchall()
    return [dict(r) for r in rows]


def _user_label(index: int) -> str:
    if index < 26:
        return f"User{chr(ord('A') + index)}"
    return f"User{index + 1}"


def _build_transcript(
    rows: Sequence[dict[str, Any]],
    max_chars: int,
    runtime_names: Sequence[str],
) -> tuple[str, dict[str, str], dict[str, str], list[dict[str, Any]]]:
    """Return `(transcript, anonymous label -> subject_id, E-label -> event_id, used rows)`."""
    mapping: dict[str, str] = {}
    label_to_event: dict[str, str] = {}
    lines: list[str] = []
    used: list[dict[str, Any]] = []
    total = 0
    for row in rows:
        content = redact_text(row.get("content"), runtime_names=runtime_names)
        content = " ".join(content.replace("<", "").replace(">", "").split()).strip()
        if not content:
            # Safely processed (watermark may advance), but nothing to send for this row.
            used.append(row)
            continue
        remaining = max_chars - total
        if remaining <= 0:
            break
        event_label = f"E{len(label_to_event) + 1}"
        label_to_event[event_label] = str(row["event_id"])
        if int(row.get("is_bot") or 0) == 1:
            label = "Bot"
        else:
            sender_id = str(row.get("sender_id") or "")
            if sender_id not in mapping:
                mapping[_user_label(len(mapping))] = sender_id
            label = next(k for k, v in mapping.items() if v == sender_id)
        line = f"[{event_label}] {label}: {content[:_MAX_LINE_CHARS]}"
        if len(line) > remaining:
            line = line[:remaining].rstrip()
        if line:
            lines.append(line)
            total += len(line) + 1
            used.append(row)
        if total >= max_chars:
            break
    return "\n".join(lines), mapping, label_to_event, used


def _clean_text(raw: Any, max_chars: int) -> str:
    return " ".join(str(raw or "").replace("<", "").replace(">", "").split()).strip()[:max_chars]


def _map_sources(raw: Any, label_to_event: dict[str, str]) -> list[str]:
    if isinstance(raw, str):
        raw = [raw]
    if not isinstance(raw, list):
        return []
    out: list[str] = []
    for item in raw:
        event_id = label_to_event.get(str(item))
        if event_id and event_id not in out:
            out.append(event_id)
    return out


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


def _replace_sources(
    conn: Any, scope_id: str, asset_type: str, asset_id: str, sources: Sequence[str]
) -> None:
    """Keep derived_sources exactly in sync with an asset's current source list."""
    conn.execute(
        "DELETE FROM derived_sources WHERE scope_id = ? AND asset_type = ? AND asset_id = ?",
        (scope_id, asset_type, asset_id),
    )
    _link_sources(conn, scope_id, asset_type, asset_id, sources)


def _build_drafts(
    payload: dict[str, Any],
    *,
    label_to_subject: dict[str, str],
    label_to_event: dict[str, str],
    runtime_names: Sequence[str],
) -> tuple[Any, list[dict[str, Any]], list[dict[str, Any]]]:
    """Validate strict JSON shape and return scrubbed drafts `(episode, profiles, styles)`."""
    if not {"episode", "profiles", "styles"} <= payload.keys():
        raise ValueError("missing_keys")
    episode_raw = payload.get("episode")
    profiles_raw = payload.get("profiles")
    styles_raw = payload.get("styles")
    if episode_raw is not None and not isinstance(episode_raw, dict):
        raise ValueError("bad_episode")
    if profiles_raw is not None and not isinstance(profiles_raw, list):
        raise ValueError("bad_profiles")
    if styles_raw is not None and not isinstance(styles_raw, list):
        raise ValueError("bad_styles")

    episode: dict[str, Any] | None = None
    if isinstance(episode_raw, dict):
        summary = _clean_text(
            redact_text(episode_raw.get("summary"), runtime_names=runtime_names),
            _MAX_SUMMARY_CHARS,
        )
        sources = _map_sources(episode_raw.get("source_event_ids"), label_to_event)
        if summary and sources:
            episode = {"summary": summary, "sources": sources}

    profiles: list[dict[str, Any]] = []
    for item in profiles_raw or []:
        if not isinstance(item, dict):
            continue
        label = str(item.get("subject") or "").strip()
        subject_id = label_to_subject.get(label)
        profile_text = _clean_text(
            redact_text(item.get("profile_text"), runtime_names=runtime_names),
            _MAX_PROFILE_CHARS,
        )
        sources = _map_sources(item.get("source_event_ids"), label_to_event)
        if not subject_id or not profile_text or not sources:
            continue
        display_name = _clean_text(
            redact_text(item.get("display_name") or label, runtime_names=runtime_names), 40
        )
        try:
            familiarity = max(1, min(5, int(item.get("familiarity") or 1)))
        except (TypeError, ValueError):
            familiarity = 1
        profiles.append(
            {
                "subject_id": subject_id,
                "display_name": display_name,
                "profile_text": profile_text,
                "familiarity": familiarity,
                "sources": sources,
            }
        )

    styles: list[dict[str, Any]] = []
    for item in styles_raw or []:
        if not isinstance(item, dict):
            continue
        situation = _clean_text(
            redact_text(item.get("situation"), runtime_names=runtime_names), 120
        )
        style = _clean_text(
            redact_text(item.get("style"), runtime_names=runtime_names), _MAX_STYLE_CHARS
        )
        sources = _map_sources(item.get("source_event_ids"), label_to_event)
        if not situation or not style or not sources:
            continue
        styles.append({"situation": situation, "style": style, "sources": sources})
    return episode, profiles, styles


def _fail(reason: str, *, processed: int, llm_calls: int, watermark: int) -> dict[str, Any]:
    return {
        "ok": False,
        "reason": reason,
        "processed": processed,
        "llm_calls": llm_calls,
        "watermark": watermark,
        "episodes": 0,
        "profiles": 0,
        "styles": 0,
    }


def run_memory_consolidation(
    db: Database,
    provider: LLMProvider,
    scope_id: str,
    *,
    max_messages: int = 200,
    max_chars: int = 12000,
    timeout_s: float = 60.0,
    should_stop: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Consolidate one scope's unread Silver messages into long-term assets.

    Returns a JSON-safe summary. On any LLM/parse/forget/shutdown failure the watermark is
    untouched and no assets are written, so the next invocation retries the same batch.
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

    runtime_names = collect_scope_runtime_names(db, scope_id)
    transcript, label_to_subject, label_to_event, used_rows = _build_transcript(
        rows, max(200, int(max_chars)), runtime_names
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
            session_key="consolidation",
        )
    except Exception as exc:  # noqa: BLE001 - fail closed on provider timeout/error
        return _fail(
            f"provider_error:{type(exc).__name__}",
            processed=len(used_rows),
            llm_calls=1,
            watermark=current_wm,
        )

    try:
        payload = json.loads(_strip_fence(resp.content))
    except Exception:
        return _fail(
            "invalid_json",
            processed=len(used_rows),
            llm_calls=1,
            watermark=current_wm,
        )
    if not isinstance(payload, dict):
        return _fail(
            "invalid_json",
            processed=len(used_rows),
            llm_calls=1,
            watermark=current_wm,
        )
    try:
        episode, profiles, styles = _build_drafts(
            payload,
            label_to_subject=label_to_subject,
            label_to_event=label_to_event,
            runtime_names=runtime_names,
        )
    except Exception:
        return _fail(
            "invalid_payload",
            processed=len(used_rows),
            llm_calls=1,
            watermark=current_wm,
        )

    if episode is None and not profiles and not styles:
        return _fail(
            "empty_payload",
            processed=len(used_rows),
            llm_calls=1,
            watermark=current_wm,
        )

    if should_stop is not None and should_stop():
        return _fail(
            "stopped",
            processed=len(used_rows),
            llm_calls=1,
            watermark=current_wm,
        )

    timestamps = [float(r.get("source_time") or r.get("created_at") or 0.0) for r in used_rows]
    period_start = min(timestamps) if timestamps else 0.0
    period_end = max(timestamps) if timestamps else 0.0
    max_processed_id = max(int(r["id"]) for r in used_rows)
    now = time.time()

    episodes = profiles_written = styles_written = 0
    try:
        with db.transaction() as conn:
            # Re-check tombstones inside the write transaction: /forget may have committed
            # while the provider call was in flight.
            forgotten_rows = conn.execute(
                "SELECT source_event_id FROM forgotten_sources WHERE scope_id = ?",
                (scope_id,),
            ).fetchall()
            forgotten = {str(r["source_event_id"]) for r in forgotten_rows}
            all_sources = list((episode or {}).get("sources", []))
            for item in profiles:
                all_sources.extend(item["sources"])
            for item in styles:
                all_sources.extend(item["sources"])
            if forgotten.intersection(all_sources):
                raise _ForgottenSourceError()

            if should_stop is not None and should_stop():
                raise _StoppedError()

            if episode is not None:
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
                        episode["summary"],
                        json.dumps(episode["sources"], ensure_ascii=False),
                        now,
                        now,
                    ),
                )
                _replace_sources(
                    conn, scope_id, ASSET_EPISODE, str(cur.lastrowid), episode["sources"]
                )
                episodes += 1

            for item in profiles:
                existing = conn.execute(
                    """
                    SELECT display_name, profile_text, familiarity
                    FROM member_profiles
                    WHERE scope_id = ? AND subject_id = ?
                    """,
                    (scope_id, item["subject_id"]),
                ).fetchone()
                merged_text = item["profile_text"]
                display_name = item["display_name"]
                familiarity = item["familiarity"]
                if existing is not None:
                    old_text = str(existing["profile_text"] or "")
                    if old_text and old_text not in merged_text:
                        merged_text = (merged_text + "；" + old_text)[:_MAX_PROFILE_CHARS].rstrip("；")
                    display_name = display_name or str(existing["display_name"] or "")
                    familiarity = max(familiarity, int(existing["familiarity"] or 1))
                conn.execute(
                    """
                    INSERT INTO member_profiles
                        (scope_id, subject_id, display_name, profile_text,
                         familiarity, source_event_ids_json, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(scope_id, subject_id) DO UPDATE SET
                        display_name = excluded.display_name,
                        profile_text = excluded.profile_text,
                        familiarity = excluded.familiarity,
                        source_event_ids_json = excluded.source_event_ids_json,
                        updated_at = excluded.updated_at
                    """,
                    (
                        scope_id,
                        item["subject_id"],
                        display_name,
                        merged_text,
                        familiarity,
                        json.dumps(item["sources"], ensure_ascii=False),
                        now,
                    ),
                )
                _replace_sources(
                    conn, scope_id, ASSET_PROFILE, item["subject_id"], item["sources"]
                )
                profiles_written += 1

            for item in styles:
                existing = conn.execute(
                    """
                    SELECT id FROM expression_styles
                    WHERE scope_id = ? AND situation = ? AND style = ?
                    ORDER BY id ASC LIMIT 1
                    """,
                    (scope_id, item["situation"], item["style"]),
                ).fetchone()
                if existing is not None:
                    asset_id = str(int(existing["id"]))
                    conn.execute(
                        """
                        UPDATE expression_styles
                        SET source_event_ids_json = ?, updated_at = ?
                        WHERE id = ? AND scope_id = ?
                        """,
                        (
                            json.dumps(item["sources"], ensure_ascii=False),
                            now,
                            int(existing["id"]),
                            scope_id,
                        ),
                    )
                else:
                    cur = conn.execute(
                        """
                        INSERT INTO expression_styles
                            (scope_id, situation, style, source_event_ids_json, created_at, updated_at)
                        VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (
                            scope_id,
                            item["situation"],
                            item["style"],
                            json.dumps(item["sources"], ensure_ascii=False),
                            now,
                            now,
                        ),
                    )
                    asset_id = str(cur.lastrowid)
                _replace_sources(conn, scope_id, ASSET_STYLE, asset_id, item["sources"])
                styles_written += 1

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
    except _ForgottenSourceError:
        return _fail(
            "source_forgotten",
            processed=len(used_rows),
            llm_calls=1,
            watermark=current_wm,
        )
    except _StoppedError:
        return _fail(
            "stopped",
            processed=len(used_rows),
            llm_calls=1,
            watermark=current_wm,
        )
    except Exception as exc:  # noqa: BLE001 - rollback keeps assets/watermark consistent
        return _fail(
            f"write_error:{type(exc).__name__}",
            processed=len(used_rows),
            llm_calls=1,
            watermark=current_wm,
        )

    return {
        "ok": True,
        "processed": len(used_rows),
        "llm_calls": 1,
        "watermark": max_processed_id,
        "episodes": episodes,
        "profiles": profiles_written,
        "styles": styles_written,
    }
