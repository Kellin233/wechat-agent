"""Super-admin-only permission delegation and dynamic group policy tools.

Security invariant:
- Every tool here is `admin_only=True` (`actor.is_admin` == `WECHAT_ADMIN_ID`).
- Granted members (even `group_mod`) NEVER see these tools and CANNOT re-delegate
  permissions to anyone else or modify group limits/policies.
"""

from __future__ import annotations

import hashlib
import json
import time
from typing import Any

from wechat_agent.core.tools import ToolContext, ToolRegistry, ToolSpec, get_disabled_tools
from wechat_agent.rsi.diagnosis import collect_known_runtime_names, scrub_sensitive_text
from wechat_agent.types import ToolResult

MAX_UPGRADE_REQUEST_CHARS = 500

CAPABILITY_ALIASES: dict[str, str] = {
    "manage_quotes": "manage_quotes",
    "管理金句": "manage_quotes",
    "删金句": "manage_quotes",
    "manage_memory": "manage_memory",
    "管理记忆": "manage_memory",
    "管理群记忆": "manage_memory",
    "记人": "manage_memory",
    "repeat_reminder": "repeat_reminder",
    "重复提醒": "repeat_reminder",
    "no_cooldown": "no_cooldown",
    "免冷却": "no_cooldown",
    "group_mod": "group_mod",
    "群小管": "group_mod",
    "小管": "group_mod",
    "群管理": "group_mod",
}

CAPABILITY_LABELS: dict[str, str] = {
    "manage_quotes": "管理金句",
    "manage_memory": "管理群记忆",
    "repeat_reminder": "重复提醒/不限条数",
    "no_cooldown": "免冷却限流",
    "group_mod": "群小管（含金句/记忆/重复提醒/免冷却，不可转授）",
}

FEATURE_ALIASES: dict[str, str] = {
    "词云": "group_wordcloud",
    "group_wordcloud": "group_wordcloud",
    "总结": "group_summary",
    "group_summary": "group_summary",
    "榜单": "group_stats",
    "group_stats": "group_stats",
    "画像": "member_profile",
    "member_profile": "member_profile",
    "金句": "random_quote",
    "录金句": "save_quote",
    "save_quote": "save_quote",
    "运势": "daily_fortune",
    "daily_fortune": "daily_fortune",
    "海龟汤": "turtle_soup",
    "turtle_soup": "turtle_soup",
    "摘要": "read_url",
    "网页摘要": "read_url",
    "read_url": "read_url",
    "url_summary": "read_url",
    "搜索": "web_search",
    "联网搜索": "web_search",
    "web_search": "web_search",
    "自动记忆": "memory",
    "记忆": "memory",
    "memory": "memory",
    "save_self_preference": "memory",
    "提醒": "reminder",
    "reminder": "reminder",
    "add_reminder": "reminder",
    "表情包": "send_sticker",
    "send_sticker": "send_sticker",
}


def _normalize_capability(raw: str) -> str | None:
    s = raw.strip()
    if not s:
        return None
    if s in CAPABILITY_ALIASES:
        return CAPABILITY_ALIASES[s]
    low = s.lower()
    if low in CAPABILITY_ALIASES:
        return CAPABILITY_ALIASES[low]
    if low in FEATURE_ALIASES:
        return f"tool:{FEATURE_ALIASES[low]}"
    if s in FEATURE_ALIASES:
        return f"tool:{FEATURE_ALIASES[s]}"
    if low.startswith("tool:"):
        return low
    return None


def _ensure_group_settings(ctx: ToolContext) -> None:
    with ctx.db.transaction() as conn:
        conn.execute(
            "INSERT OR IGNORE INTO group_settings (scope_id, conversation_id, updated_at) VALUES (?, ?, ?)",
            (ctx.scope.scope_id, ctx.scope.conversation_id, time.time()),
        )


def _h_grant_permission(ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
    target = str(args.get("target") or "").strip()
    cap_raw = str(args.get("capability") or "").strip()
    if not target and ctx.raw_args:
        parts = ctx.raw_args.split(None, 1)
        if len(parts) == 2:
            target, cap_raw = parts[0].strip(), parts[1].strip()
    if not target or not cap_raw:
        return ToolResult(
            ok=False,
            display_text="用法：`/赋权 <群友昵称> <权限名>`（权限：管理金句 / 管理记忆 / 重复提醒 / 免冷却 / 群小管）",
            llm_summary="缺少目标群友或权限名",
            error="invalid_args",
        )

    cap = _normalize_capability(cap_raw)
    if cap is None:
        return ToolResult(
            ok=False,
            display_text=f"未识别权限「{cap_raw}」，可选：管理金句、管理记忆、重复提醒、免冷却、群小管。",
            llm_summary=f"无效权限名：{cap_raw}",
            error="invalid_capability",
        )

    match, candidates = ctx.memory.resolve_member(target)
    if match is None:
        if len(candidates) > 1:
            names = "、".join(f"{n}({u})" for u, n in candidates[:5])
            msg = f"匹配到多位重名群友：{names}，请指明具体哪位。"
        else:
            msg = f"本群暂未记录过「{target}」的发言，等 TA 发句话后再授权。"
        return ToolResult(ok=False, display_text=msg, llm_summary=msg, error="member_not_resolved")

    uid, name = match
    with ctx.db.transaction() as conn:
        conn.execute(
            """
            INSERT OR IGNORE INTO member_grants (scope_id, user_id, capability, granted_by, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (ctx.scope.scope_id, uid, cap, ctx.actor.user_id, time.time()),
        )

    label = CAPABILITY_LABELS.get(cap, cap)
    msg = f"✅ 已在本群授予「{name}」权限：{label}（仅限本群生效，且不可转授他人）"
    return ToolResult(ok=True, data={"user_id": uid, "name": name, "capability": cap}, display_text=msg, llm_summary=msg)


def _h_revoke_permission(ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
    target = str(args.get("target") or "").strip()
    cap_raw = str(args.get("capability") or "all").strip()
    if not target and ctx.raw_args:
        parts = ctx.raw_args.split(None, 1)
        target = parts[0].strip()
        cap_raw = parts[1].strip() if len(parts) > 1 else "all"
    if not target:
        return ToolResult(ok=False, display_text="用法：`/收权 <群友昵称> [权限名|all]`", error="invalid_args")

    match, _ = ctx.memory.resolve_member(target)
    if match is None:
        msg = f"本群未找到「{target}」。"
        return ToolResult(ok=False, display_text=msg, llm_summary=msg, error="member_not_found")
    uid, name = match

    with ctx.db.transaction() as conn:
        if cap_raw.lower() in ("all", "全部", "所有", ""):
            cur = conn.execute(
                "DELETE FROM member_grants WHERE scope_id = ? AND user_id = ?",
                (ctx.scope.scope_id, uid),
            )
            desc = "全部本群权限"
        else:
            cap = _normalize_capability(cap_raw)
            if cap is None:
                return ToolResult(ok=False, display_text=f"未识别权限「{cap_raw}」。", error="invalid_capability")
            cur = conn.execute(
                "DELETE FROM member_grants WHERE scope_id = ? AND user_id = ? AND capability = ?",
                (ctx.scope.scope_id, uid, cap),
            )
            desc = CAPABILITY_LABELS.get(cap, cap)

    if cur.rowcount <= 0:
        msg = f"「{name}」在本群本来就没有该权限。"
        return ToolResult(ok=True, display_text=msg, llm_summary=msg)
    msg = f"✅ 已收回「{name}」的{desc}。"
    return ToolResult(ok=True, data={"user_id": uid, "removed": cur.rowcount}, display_text=msg, llm_summary=msg)


def _h_list_permissions(ctx: ToolContext, _args: dict[str, Any]) -> ToolResult:
    with ctx.db.read() as conn:
        rows = conn.execute(
            "SELECT user_id, capability FROM member_grants WHERE scope_id = ? ORDER BY user_id, capability",
            (ctx.scope.scope_id,),
        ).fetchall()
    if not rows:
        msg = "本群目前没有额外赋权记录（仅超级管理员拥有管理权限）。"
        return ToolResult(ok=True, data={"grants": {}}, display_text=msg, llm_summary=msg)

    by_user: dict[str, list[str]] = {}
    for r in rows:
        uid = str(r["user_id"])
        cap = str(r["capability"])
        by_user.setdefault(uid, []).append(CAPABILITY_LABELS.get(cap, cap))

    lines = ["🔐 本群已授权成员列表（均不可二次转授）："]
    for uid, caps in by_user.items():
        name = ctx.memory.get_member_name(uid)
        lines.append(f"- {name}：{'、'.join(caps)}")
    text = "\n".join(lines)
    return ToolResult(ok=True, data={"grants": by_user}, display_text=text, llm_summary=text)


def _h_update_group_policy(ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
    _ensure_group_settings(ctx)
    bounds: dict[str, tuple[float, float, str]] = {
        "reminder_user_limit": (1, 20, "每人提醒上限"),
        "reminder_group_limit": (5, 100, "全群提醒上限"),
        "auto_memory_user_limit": (0, 30, "每人自动特征上限"),
        "cooldown_s": (0, 120, "回复冷却秒数"),
        "hourly_cap": (5, 200, "每小时回复上限"),
    }
    key_aliases: dict[str, str] = {
        "reminder_user_limit": "reminder_user_limit",
        "每人提醒上限": "reminder_user_limit",
        "提醒上限": "reminder_user_limit",
        "reminder_group_limit": "reminder_group_limit",
        "全群提醒上限": "reminder_group_limit",
        "auto_memory_user_limit": "auto_memory_user_limit",
        "每人自动特征上限": "auto_memory_user_limit",
        "自动记忆上限": "auto_memory_user_limit",
        "cooldown_s": "cooldown_s",
        "冷却": "cooldown_s",
        "冷却秒数": "cooldown_s",
        "hourly_cap": "hourly_cap",
        "小时上限": "hourly_cap",
    }
    parsed_args = dict(args)
    if not parsed_args and ctx.raw_args:
        for tok in ctx.raw_args.split():
            if "=" in tok:
                k_raw, v_raw = tok.split("=", 1)
                col = key_aliases.get(k_raw.strip()) or key_aliases.get(k_raw.strip().lower())
                if col:
                    try:
                        parsed_args[col] = float(v_raw) if col == "cooldown_s" else int(v_raw)
                    except ValueError:
                        return ToolResult(ok=False, display_text=f"参数值无效：{tok}", error="invalid_args")
        if not parsed_args:
            parts = ctx.raw_args.split()
            if len(parts) == 2:
                col = key_aliases.get(parts[0].strip()) or key_aliases.get(parts[0].strip().lower())
                if col:
                    try:
                        parsed_args[col] = float(parts[1]) if col == "cooldown_s" else int(parts[1])
                    except ValueError:
                        return ToolResult(ok=False, display_text=f"参数值无效：{parts[1]}", error="invalid_args")

    updates: dict[str, Any] = {}
    notes: list[str] = []
    for col, (lo, hi, label) in bounds.items():
        if col in parsed_args and parsed_args[col] is not None:
            val = float(parsed_args[col]) if col == "cooldown_s" else int(parsed_args[col])
            if not (lo <= val <= hi):
                msg = f"{label} 超出安全范围（允许 {lo} ~ {hi}）。"
                return ToolResult(ok=False, display_text=msg, llm_summary=msg, error="out_of_bounds")
            updates[col] = val
            notes.append(f"{label} → {val}")

    if not updates:
        with ctx.db.read() as conn:
            row = dict(
                conn.execute("SELECT * FROM group_settings WHERE scope_id = ?", (ctx.scope.scope_id,)).fetchone()
            )
        disabled = sorted(get_disabled_tools(ctx.db, ctx.scope))
        msg = (
            f"⚙️ 本群当前策略：\n"
            f"- 每人提醒上限：{row['reminder_user_limit']} 条 | 全群上限：{row['reminder_group_limit']} 条\n"
            f"- 每人自动特征上限：{row['auto_memory_user_limit']} 条\n"
            f"- 冷却秒数：{row['cooldown_s'] if row['cooldown_s'] >= 0 else '默认'} | 小时上限：{row['hourly_cap'] if row['hourly_cap'] >= 0 else '默认'}\n"
            f"- 已关闭功能：{', '.join(disabled) if disabled else '无'}"
        )
        return ToolResult(ok=True, data=row, display_text=msg, llm_summary=msg)

    set_clause = ", ".join(f"{k} = ?" for k in updates) + ", updated_at = ?"
    params = list(updates.values()) + [time.time(), ctx.scope.scope_id]
    with ctx.db.transaction() as conn:
        conn.execute(f"UPDATE group_settings SET {set_clause} WHERE scope_id = ?", params)

    msg = "✅ 已更新本群策略：" + "；".join(notes)
    return ToolResult(ok=True, data=updates, display_text=msg, llm_summary=msg)


def _h_toggle_group_feature(ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
    _ensure_group_settings(ctx)
    feat_raw = str(args.get("feature") or "").strip()
    enabled_val = args.get("enabled")
    if not feat_raw and ctx.raw_args:
        parts = ctx.raw_args.split(None, 1)
        if len(parts) == 2:
            feat_raw = parts[0].strip()
            enabled_val = parts[1].strip().lower() in ("on", "开", "开启", "true", "1")
    if not feat_raw or enabled_val is None:
        return ToolResult(ok=False, display_text="用法：`/功能开关 <功能名> on|off`（如 `/功能开关 海龟汤 off`）", error="invalid_args")

    tool_name = FEATURE_ALIASES.get(feat_raw) or FEATURE_ALIASES.get(feat_raw.lower())
    if not tool_name:
        return ToolResult(
            ok=False,
            display_text=f"未找到可开关的功能「{feat_raw}」，支持：词云、总结、榜单、画像、金句、运势、海龟汤、摘要、搜索、提醒、表情包。",
            llm_summary=f"未识别功能：{feat_raw}",
            error="unknown_feature",
        )

    disabled = get_disabled_tools(ctx.db, ctx.scope)
    if bool(enabled_val):
        disabled.discard(tool_name)
        verb = "开启"
    else:
        disabled.add(tool_name)
        verb = "关闭"

    with ctx.db.transaction() as conn:
        conn.execute(
            "UPDATE group_settings SET disabled_tools_json = ?, updated_at = ? WHERE scope_id = ?",
            (json.dumps(sorted(disabled), ensure_ascii=False), time.time(), ctx.scope.scope_id),
        )
    msg = f"✅ 已在本群{verb}「{feat_raw}」（{tool_name}）功能。"
    return ToolResult(ok=True, data={"feature": tool_name, "enabled": bool(enabled_val)}, display_text=msg, llm_summary=msg)


def _require_runtime(ctx: ToolContext) -> Any | None:
    runtime = getattr(ctx, "runtime", None)
    if runtime is None:
        return None
    return runtime


def _h_submit_feature_upgrade(ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
    """Queue an admin feature request as a scoped, pending-review L3 draft (no LLM)."""
    raw = str(args.get("request") or "").strip()
    if not raw and ctx.raw_args:
        raw = ctx.raw_args.strip()
    if not raw:
        return ToolResult(
            ok=False,
            display_text="用法：`/升级 <需求描述>`（别名 `/提需求`）",
            llm_summary="缺少需求描述",
            error="invalid_args",
        )
    if len(raw) > MAX_UPGRADE_REQUEST_CHARS:
        msg = f"需求描述过长（最多 {MAX_UPGRADE_REQUEST_CHARS} 字），未写入草稿。"
        return ToolResult(ok=False, display_text=msg, llm_summary=msg, error="request_too_long")

    runtime = _require_runtime(ctx)
    if runtime is None:
        msg = "自进化控制面当前不可用。"
        return ToolResult(ok=False, display_text=msg, llm_summary=msg, error="runtime_unavailable")

    # Never persist the raw admin text: reuse the deterministic privacy scrubber
    # (with DB-known nicknames) and never echo the request through logs/replies.
    runtime_names = collect_known_runtime_names(ctx.db)
    normalized = " ".join(
        scrub_sensitive_text(raw, runtime_names=runtime_names).split()
    ).strip()
    digest = hashlib.sha256(normalized.lower().encode("utf-8")).hexdigest()[:16]
    title = normalized[:80] or "管理员提交的功能需求"

    draft, created = runtime.evolution_store.upsert_draft(
        fingerprint=f"feature-{digest}",
        classification="L3_FEATURE",
        title=title,
        summary=normalized,
        suspected_files=[],
        allow_feature_pending=True,
    )
    verb = "新建" if created else "合并到现有"
    msg = f"✅ 已{verb}功能草稿 {draft.draft_id}（状态：{draft.status}，仅入队待人工审核）"
    return ToolResult(
        ok=True,
        data={
            "draft_id": draft.draft_id,
            "created": created,
            "status": draft.status,
            "classification": draft.classification,
        },
        display_text=msg,
        llm_summary=msg,
    )


_DRAFT_STATUS_ZH: dict[str, str] = {
    "pending_review": "待审核",
    "needs_human": "需人工拍板",
    "issue_created": "已建单",
    "pr_opened": "已提PR",
    "merged": "已合并",
    "rejected": "已驳回",
}

_DRAFT_CLASS_ZH: dict[str, str] = {
    "L1_PROMPT": "话术优化",
    "L2_BUG": "缺陷修复",
    "L3_FEATURE": "新能力/扩展",
}


def _scrub_line(text: str, runtime_names: Any, limit: int) -> str:
    cleaned = scrub_sensitive_text(str(text or ""), runtime_names=runtime_names)
    cleaned = " ".join(cleaned.split()).strip()
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: max(1, limit - 1)] + "…"


def _format_draft_brief(idx: int, draft: Any, runtime_names: Any) -> list[str]:
    st_zh = _DRAFT_STATUS_ZH.get(str(draft.status or ""), str(draft.status or ""))
    cls_zh = _DRAFT_CLASS_ZH.get(str(draft.classification or ""), str(draft.classification or ""))
    title = _scrub_line(draft.title, runtime_names, 64)
    summary = _scrub_line(draft.summary, runtime_names, 110)
    advice_src = str(draft.expected_behavior or "").strip() or str(draft.root_cause_hypothesis or "").strip()
    advice = _scrub_line(advice_src, runtime_names, 100)
    out = [f"{idx}. 【{st_zh} · {cls_zh}】{title}（{draft.draft_id}）"]
    if summary:
        out.append(f"   • 问题：{summary}")
    if advice:
        out.append(f"   • 方向：{advice}")
    return out


def _format_draft_detail(draft: Any, runtime_names: Any) -> str:
    st_zh = _DRAFT_STATUS_ZH.get(str(draft.status or ""), str(draft.status or ""))
    cls_zh = _DRAFT_CLASS_ZH.get(str(draft.classification or ""), str(draft.classification or ""))
    lines = [
        f"📋 草稿详情：{draft.draft_id}",
        f"- 标题：{_scrub_line(draft.title, runtime_names, 100)}",
        f"- 状态：{st_zh} | 分类：{cls_zh} | 命中次数：{int(draft.signal_count or 1)}",
    ]
    if draft.summary:
        lines.append(f"- 体验问题：{_scrub_line(draft.summary, runtime_names, 260)}")
    if draft.root_cause_hypothesis:
        lines.append(f"- 原因排查：{_scrub_line(draft.root_cause_hypothesis, runtime_names, 260)}")
    if draft.expected_behavior:
        lines.append(f"- 预期改进：{_scrub_line(draft.expected_behavior, runtime_names, 220)}")
    if draft.repro_steps:
        lines.append(f"- 复现路径：{_scrub_line(draft.repro_steps, runtime_names, 220)}")
    return "\n".join(lines)


def _h_evolution_checkup(ctx: ToolContext, _args: dict[str, Any]) -> ToolResult:
    """Run the canonical runtime diagnosis path once (same as scheduler/HTTP), or inspect a draft by ID."""
    runtime = _require_runtime(ctx)
    if runtime is None:
        msg = "自进化控制面当前不可用。"
        return ToolResult(ok=False, display_text=msg, llm_summary=msg, error="runtime_unavailable")

    runtime_names = collect_known_runtime_names(ctx.db)
    raw_arg = str(ctx.raw_args or "").strip()
    if raw_arg.startswith("draft-"):
        draft = runtime.evolution_store.get_draft(raw_arg)
        if draft is None:
            msg = f"未找到草稿：{raw_arg}"
            return ToolResult(ok=False, display_text=msg, llm_summary=msg, error="draft_not_found")
        msg = _format_draft_detail(draft, runtime_names)
        return ToolResult(ok=True, data={"draftId": draft.draft_id}, display_text=msg, llm_summary=msg)

    try:
        # Match the scheduled diagnosis entrypoint (`_run_scheduled_diagnosis`).
        res = runtime.run_evolution_diagnosis(limit=25)
    except Exception as exc:  # noqa: BLE001 - command must never crash the turn
        msg = f"⚠️ 体检执行失败：{type(exc).__name__}"
        return ToolResult(ok=False, display_text=msg, llm_summary=msg, error="diagnosis_failed")

    if not res.get("ok"):
        err = str(res.get("error") or "unknown_error")
        msg = f"⚠️ 体检未完成：{err}"
        return ToolResult(ok=False, display_text=msg, llm_summary=msg, error=err)

    reviewed = int(res.get("signalsReviewed") or 0)
    created = int(res.get("draftsCreated") or 0)
    updated = int(res.get("draftsUpdated") or 0)
    draft_ids = [str(x) for x in (res.get("draftIds") or [])][:5]
    lines = [
        "🩺 体检完成（本次）：",
        f"- 处理信号：{reviewed} 条",
        f"- 新建草稿：{created} 条 | 合并：{updated} 条",
        "- 草稿编号：" + ("、".join(draft_ids) if draft_ids else "无"),
    ]

    shown_drafts: list[Any] = []
    for did in draft_ids:
        d = runtime.evolution_store.get_draft(did)
        if d is not None:
            shown_drafts.append(d)

    if shown_drafts:
        lines.append("")
        lines.append("📌 本次发现的问题与建议：")
        for idx, d in enumerate(shown_drafts, 1):
            lines.extend(_format_draft_brief(idx, d, runtime_names))
    else:
        open_drafts = (
            list(runtime.evolution_store.list_drafts(status="pending_review", limit=3))
            + list(runtime.evolution_store.list_drafts(status="needs_human", limit=3))
        )
        open_drafts.sort(key=lambda x: float(x.updated_at or 0.0), reverse=True)
        open_drafts = open_drafts[:3]
        if open_drafts:
            lines.append("")
            lines.append("📌 当前未处理的最新草稿（前 3 条）：")
            for idx, d in enumerate(open_drafts, 1):
                lines.extend(_format_draft_brief(idx, d, runtime_names))

    if shown_drafts or draft_ids:
        lines.append("")
        lines.append("💡 回复「/体检 <草稿编号>」可查看单条完整排查与复现步骤。")

    msg = "\n".join(lines)
    return ToolResult(
        ok=True,
        data={
            "signalsReviewed": reviewed,
            "draftsCreated": created,
            "draftsUpdated": updated,
            "draftIds": draft_ids,
        },
        display_text=msg,
        llm_summary=msg,
    )


def _h_evolution_status_report(ctx: ToolContext, _args: dict[str, Any]) -> ToolResult:
    """Report unreviewed signals, per-status draft counts, top-5 open drafts, and breaker state."""
    runtime = _require_runtime(ctx)
    if runtime is None:
        msg = "自进化控制面当前不可用。"
        return ToolResult(ok=False, display_text=msg, llm_summary=msg, error="runtime_unavailable")

    runtime_names = collect_known_runtime_names(ctx.db)
    raw_arg = str(ctx.raw_args or "").strip()
    if raw_arg.startswith("draft-"):
        draft = runtime.evolution_store.get_draft(raw_arg)
        if draft is None:
            msg = f"未找到草稿：{raw_arg}"
            return ToolResult(ok=False, display_text=msg, llm_summary=msg, error="draft_not_found")
        msg = _format_draft_detail(draft, runtime_names)
        return ToolResult(ok=True, data={"draftId": draft.draft_id}, display_text=msg, llm_summary=msg)

    try:
        status = runtime.evolution_status()
        pending = runtime.evolution_store.list_drafts(status="pending_review", limit=5)
        needs_human = runtime.evolution_store.list_drafts(status="needs_human", limit=3)
    except Exception as exc:  # noqa: BLE001 - command must never crash the turn
        msg = f"⚠️ 读取进化状态失败：{type(exc).__name__}"
        return ToolResult(ok=False, display_text=msg, llm_summary=msg, error="status_failed")

    unreviewed = int(status.get("unreviewedSignals") or 0)
    counts = {
        str(k): int(v) for k, v in (status.get("draftCounts") or {}).items()
    }
    breaker = status.get("circuitBreaker") or {}
    paused = bool(breaker.get("paused"))
    reason = scrub_sensitive_text(
        str(breaker.get("reason") or ""), runtime_names=runtime_names
    ).strip()

    lines = [
        "📊 自进化状态：",
        f"- 未审信号：{unreviewed} 条",
        "- 草稿计数："
        + ("、".join(f"{k}: {counts[k]}" for k in sorted(counts)) if counts else "无"),
    ]
    if pending:
        lines.append("- 待审前 5 条：")
        for draft in pending:
            title = _scrub_line(draft.title, runtime_names, 60)
            brief = _scrub_line(draft.summary, runtime_names, 70)
            lines.append(f"  • {draft.draft_id}：{title}")
            if brief:
                lines.append(f"    {brief}")
    else:
        lines.append("- 待审前 5 条：无")
    if needs_human:
        lines.append("- 需人工拍板（最近 3 条）：")
        for draft in needs_human:
            title = _scrub_line(draft.title, runtime_names, 60)
            lines.append(f"  • {draft.draft_id}：{title}")
    if paused:
        lines.append(f"- 熔断开关：已暂停（{reason or '手动暂停'}）")
    else:
        lines.append("- 熔断开关：正常")
    if pending or needs_human:
        lines.append("💡 回复「/进化状态 <草稿编号>」查看单条完整内容。")

    msg = "\n".join(lines)
    return ToolResult(
        ok=True,
        data={
            "unreviewedSignals": unreviewed,
            "draftCounts": counts,
            "pendingDraftIds": [d.draft_id for d in pending],
            "paused": paused,
        },
        display_text=msg,
        llm_summary=msg,
    )


def register_permission_tools(registry: ToolRegistry) -> None:
    specs = (
        ToolSpec(
            name="grant_permission",
            commands=("/赋权",),
            scopes=("group",),
            admin_only=True,
            expose_to_llm=False,
            allow_llm_for_admin=False,
            help_group="管理",
            help_usage="/赋权 <昵称> <权限>",
            help_desc="授予群友本群权限（不可二次转授）",
            description="超级管理员专用：授予本群某位群友特定权限（管理金句/管理记忆/重复提醒/免冷却/群小管，或某个具体功能名）。被授权人不可再转授给他人。",
            parameters_schema={
                "type": "object",
                "properties": {
                    "target": {"type": "string", "description": "群友昵称或 wxid"},
                    "capability": {
                        "type": "string",
                        "description": "权限名：管理金句 / 管理记忆 / 重复提醒 / 免冷却 / 群小管，或功能名如 搜索",
                    },
                },
                "required": ["target", "capability"],
                "additionalProperties": False,
            },
            handler=_h_grant_permission,
        ),
        ToolSpec(
            name="revoke_permission",
            commands=("/收权",),
            scopes=("group",),
            admin_only=True,
            expose_to_llm=False,
            allow_llm_for_admin=False,
            help_group="管理",
            help_usage="/收权 <昵称> [权限|all]",
            help_desc="收回群友在本群的已授权限",
            description="超级管理员专用：收回本群某位群友的指定权限或全部权限。",
            parameters_schema={
                "type": "object",
                "properties": {
                    "target": {"type": "string", "description": "群友昵称或 wxid"},
                    "capability": {"type": "string", "description": "权限名，不填或填 all 表示收回全部"},
                },
                "required": ["target"],
                "additionalProperties": False,
            },
            handler=_h_revoke_permission,
        ),
        ToolSpec(
            name="list_permissions",
            commands=("/权限",),
            scopes=("group",),
            admin_only=True,
            expose_to_llm=False,
            allow_llm_for_admin=False,
            help_group="管理",
            help_usage="/权限",
            help_desc="查看本群所有已授权成员",
            description="超级管理员专用：查看本群当前有哪些成员被授予了哪些权限。",
            parameters_schema={"type": "object", "properties": {}, "additionalProperties": False},
            handler=_h_list_permissions,
        ),
        ToolSpec(
            name="update_group_policy",
            commands=("/策略",),
            scopes=("group",),
            admin_only=True,
            expose_to_llm=False,
            allow_llm_for_admin=False,
            help_group="管理",
            help_usage="/策略",
            help_desc="查看或口头修改本群提醒上限/记忆上限/冷却等策略",
            description=(
                "超级管理员专用：查看或部分修改本群策略。所有参数均为可选，只需传入用户明确要求修改的字段，"
                "未传入的字段会自动保持原值不变；全部不传则返回当前策略。"
            ),
            parameters_schema={
                "type": "object",
                "properties": {
                    "reminder_user_limit": {"type": ["integer", "null"], "description": "可选：普通群友每人待触发提醒上限 (1-20)，不改则省略"},
                    "reminder_group_limit": {"type": ["integer", "null"], "description": "可选：本群总待触发提醒上限 (5-100)，不改则省略"},
                    "auto_memory_user_limit": {"type": ["integer", "null"], "description": "可选：每人自动记住特征条数上限 (0-30, 0表示关闭)，不改则省略"},
                    "cooldown_s": {"type": ["number", "null"], "description": "可选：本群普通群友回复冷却秒数 (0-120)，不改则省略"},
                    "hourly_cap": {"type": ["integer", "null"], "description": "可选：本群每小时普通群友回复上限 (5-200)，不改则省略"},
                },
                "additionalProperties": False,
            },
            handler=_h_update_group_policy,
        ),
        ToolSpec(
            name="toggle_group_feature",
            commands=("/功能开关",),
            scopes=("group",),
            admin_only=True,
            expose_to_llm=False,
            allow_llm_for_admin=False,
            help_group="管理",
            help_usage="/功能开关 <功能名> on|off",
            help_desc="按群开启或关闭指定功能（如词云/海龟汤/搜索）",
            description="超级管理员专用：在本群动态开启或关闭某项功能（如词云、总结、榜单、画像、金句、运势、海龟汤、摘要、搜索、提醒、表情包）。",
            parameters_schema={
                "type": "object",
                "properties": {
                    "feature": {"type": "string", "description": "功能名，如 海龟汤 / 词云 / 搜索 / 提醒"},
                    "enabled": {"type": "boolean", "description": "true 开启，false 关闭"},
                },
                "required": ["feature", "enabled"],
                "additionalProperties": False,
            },
            handler=_h_toggle_group_feature,
        ),
        ToolSpec(
            name="upgrade_feature",
            commands=("/升级", "/提需求"),
            scopes=("dm",),
            admin_only=True,
            expose_to_llm=False,
            allow_llm_for_admin=False,
            help_group="自进化",
            help_usage="/升级 <需求描述>",
            help_desc="登记一条新功能需求草稿（仅入队待审，不自动合并）",
            description=(
                "超级管理员私聊专用：把一条新功能需求写入待审草稿队列（L3_FEATURE，"
                "pending_review）。相同需求会按稳定指纹合并；不会自动改代码或合并到 main。"
            ),
            parameters_schema={
                "type": "object",
                "properties": {
                    "request": {"type": "string", "description": "功能需求描述（最多 500 字）"}
                },
                "required": ["request"],
                "additionalProperties": False,
            },
            handler=_h_submit_feature_upgrade,
        ),
        ToolSpec(
            name="evolution_checkup",
            commands=("/体检", "/诊断"),
            scopes=("dm",),
            admin_only=True,
            expose_to_llm=False,
            allow_llm_for_admin=False,
            help_group="自进化",
            help_usage="/体检",
            help_desc="立即跑一次离线自进化体检（limit=25，复用定时诊断路径）",
            description=(
                "超级管理员私聊专用：触发一次与定时任务相同（limit=25）的离线诊断，"
                "返回本次处理的信号数、草稿数和草稿编号；不回传原始聊天记录。"
            ),
            parameters_schema={"type": "object", "properties": {}, "additionalProperties": False},
            handler=_h_evolution_checkup,
        ),
        ToolSpec(
            name="evolution_status_report",
            commands=("/进化状态",),
            scopes=("dm",),
            admin_only=True,
            expose_to_llm=False,
            allow_llm_for_admin=False,
            help_group="自进化",
            help_usage="/进化状态",
            help_desc="查看未审信号、各状态草稿数、待审前 5 条与熔断状态",
            description=(
                "超级管理员私聊专用：汇总自进化控制面状态（未审信号数、各状态草稿数、"
                "待审前 5 条标题、熔断开关）。"
            ),
            parameters_schema={"type": "object", "properties": {}, "additionalProperties": False},
            handler=_h_evolution_status_report,
        ),
    )
    for s in specs:
        registry.register(s)
