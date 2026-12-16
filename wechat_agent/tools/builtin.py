"""Phase 1 built-in deterministic commands and low-cost read-only LLM tools."""

from __future__ import annotations

import hashlib
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from wechat_agent.core.tools import ToolContext, ToolRegistry, ToolSpec
from wechat_agent.memory.context import list_available_personas
from wechat_agent.types import ToolResult

_FORTUNE_LEVELS = (
    ("大吉", "诸事顺遂，灵感爆棚，适合推进一直想做的事。"),
    ("中吉", "稳步向好，聊天和干活都顺手，小心别熬太晚。"),
    ("小吉", "平淡里有小惊喜，适合摸鱼充电或约饭。"),
    ("平", "波澜不惊的一天，按部就班最稳妥。"),
    ("末吉", "先慢半拍观察再出手，避开冲动决定就稳了。"),
)


def _h_help(ctx: ToolContext, _args: dict[str, Any]) -> ToolResult:
    text = ctx.registry.render_help(scope=ctx.scope, actor=ctx.actor, db=ctx.db)
    return ToolResult(ok=True, display_text=text, llm_summary=text)


def _h_new(ctx: ToolContext, _args: dict[str, Any]) -> ToolResult:
    new_ver = ctx.memory.bump_context_version()
    msg = f"已开启新对话（当前上下文版本 v{new_ver}，长期记忆已保留）。"
    return ToolResult(ok=True, data={"context_version": new_ver}, display_text=msg)


def _auto_memory_limit(ctx: ToolContext) -> int:
    if ctx.scope.scope_type != "group":
        return 30
    with ctx.db.read() as conn:
        row = conn.execute(
            "SELECT auto_memory_user_limit FROM group_settings WHERE scope_id = ?",
            (ctx.scope.scope_id,),
        ).fetchone()
    return int(row["auto_memory_user_limit"]) if row is not None else 8


def _h_save_self_preference(ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
    """Auto-memory tool: saves the CURRENT SPEAKER's own stable preference/trait.

    Security invariant: strictly writes to `subject_id = ctx.actor.user_id` inside
    `ctx.scope.scope_id` (cannot tag other people; obeys per-group `auto_memory_user_limit`).
    """
    content = str(args.get("content") or "").strip()
    if not content:
        return ToolResult(ok=False, llm_summary="记忆内容为空", error="empty_content")

    if "语音" in content and any(word in content for word in ("发", "回复", "接收", "静默", "偏好")):
        return ToolResult(ok=False, error="语音回复偏好仅临时生效。")
    limit = _auto_memory_limit(ctx)
    if limit <= 0:
        return ToolResult(ok=False, llm_summary="本群已关闭自动特征记录", error="auto_memory_disabled")

    category = "private" if ctx.scope.scope_type == "dm" else "member_trait"
    existing = ctx.memory.list_items(subject_id=ctx.actor.user_id, category=category, limit=limit + 5)
    # Trim oldest non-pinned auto traits if over cap
    unpinned = [it for it in existing if not it.pinned]
    if len(unpinned) >= limit:
        oldest = sorted(unpinned, key=lambda x: (x.updated_at, x.id))[: len(unpinned) - limit + 1]
        with ctx.db.transaction() as conn:
            for it in oldest:
                conn.execute(
                    "DELETE FROM memory_items WHERE id = ? AND scope_id = ?",
                    (it.id, ctx.scope.scope_id),
                )

    item = ctx.memory.add(
        content[:180],
        subject_id=ctx.actor.user_id,
        category=category,
        importance=2,
        pinned=False,
        source_event_id=ctx.event_id or None,
    )
    msg = f"已记住 {ctx.actor.display_name} 的偏好（#{item.id}）：{item.content}"
    return ToolResult(ok=True, data={"id": item.id}, display_text=msg, llm_summary=msg)


def _h_remember(ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
    content = str(args.get("content") or ctx.raw_args).strip()
    if not content:
        return ToolResult(ok=False, display_text="用法：/记住 <要记住的内容>", error="empty_content")
    if ctx.scope.scope_type == "dm":
        item = ctx.memory.add(
            content,
            subject_id=ctx.actor.user_id,
            category="private",
            pinned=True,
            source_event_id=ctx.event_id or None,
        )
        return ToolResult(
            ok=True,
            data={"id": item.id},
            display_text=f"已记住（#{item.id}）：{item.content}",
            llm_summary=f"已置顶记住（#{item.id}）：{item.content}",
        )
    if not ctx.actor.has_capability("manage_memory"):
        return ToolResult(ok=False, display_text="群里写入全群记忆需要「管理记忆」权限或管理员身份。", error="forbidden")
    item = ctx.memory.add(
        content,
        subject_id=ctx.scope.conversation_id,
        category="group_culture",
        pinned=True,
        source_event_id=ctx.event_id or None,
    )
    return ToolResult(
        ok=True,
        data={"id": item.id},
        display_text=f"已记录本群特征（#{item.id}）：{item.content}",
        llm_summary=f"已记录本群特征（#{item.id}）：{item.content}",
    )


def _h_remember_member(ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
    target_query = str(args.get("target") or "").strip()
    trait = str(args.get("trait") or "").strip()
    if (not target_query or not trait) and ctx.raw_args:
        parts = ctx.raw_args.split(None, 1)
        if len(parts) == 2:
            target_query, trait = parts[0].strip(), parts[1].strip()
    if not target_query or not trait:
        return ToolResult(ok=False, display_text="用法：/记人 <群友昵称> <特征描述>", llm_summary="缺少群友昵称或特征", error="invalid_args")
    match, candidates = ctx.memory.resolve_member(target_query)
    if match is None:
        if len(candidates) > 1:
            names = "、".join(f"{n}({uid})" for uid, n in candidates[:5])
            msg = f"匹配到多位重名群友：{names}，请改用更精确的昵称或 wxid。"
            return ToolResult(ok=False, display_text=msg, llm_summary=msg, error="ambiguous_member")
        msg = f"本群暂未记录过「{target_query}」的发言记录，等 TA 在群里发句话后再记吧。"
        return ToolResult(ok=False, display_text=msg, llm_summary=msg, error="member_not_found")
    uid, name = match
    item = ctx.memory.add(
        trait,
        subject_id=uid,
        category="member_trait",
        importance=2,
        source_event_id=ctx.event_id or None,
    )
    msg = f"已记住「{name}」在本群的特征（#{item.id}）：{item.content}"
    return ToolResult(ok=True, data={"id": item.id, "subject_id": uid}, display_text=msg, llm_summary=msg)


def _h_remember_group(ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
    content = str(args.get("content") or ctx.raw_args).strip()
    if not content:
        return ToolResult(ok=False, display_text="用法：/记群 <本群文化/黑话/约定>", llm_summary="缺少群特征内容", error="empty_content")
    item = ctx.memory.add(
        content,
        subject_id=ctx.scope.conversation_id,
        category="group_culture",
        importance=3,
        pinned=True,
        source_event_id=ctx.event_id or None,
    )
    msg = f"已记录本群特征（#{item.id}）：{item.content}"
    return ToolResult(ok=True, data={"id": item.id}, display_text=msg, llm_summary=msg)


def _h_list_memories(ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
    target = str(args.get("target") or ctx.raw_args).strip()
    subject_id: str | None = None
    if target and ctx.scope.scope_type == "group":
        match, candidates = ctx.memory.resolve_member(target)
        if match is None:
            if len(candidates) > 1:
                names = "、".join(n for _, n in candidates[:5])
                msg = f"匹配到多位重名群友（{names}），请指明具体成员。"
                return ToolResult(ok=False, display_text=msg, llm_summary=msg, error="ambiguous_member")
            msg = f"本群暂无关于「{target}」的记录。"
            return ToolResult(ok=True, data={"items": []}, display_text=msg, llm_summary=msg)
        subject_id = match[0]

    items = ctx.memory.list_items(subject_id=subject_id, limit=20)
    if ctx.scope.scope_type == "group" and not target:
        with ctx.db.read() as conn:
            row = conn.execute("SELECT persona FROM scopes WHERE scope_id=?", (ctx.scope.scope_id,)).fetchone()
        role = (row["persona"] if row else "") or getattr(ctx.config, "default_persona", "")
        if role:
            items += ctx.memory.list_items(subject_id=role, category="persona_note", limit=3)
    if not items:
        msg = "当前会话暂无长期记忆。"
        return ToolResult(ok=True, data={"items": []}, display_text=msg, llm_summary=msg)

    lines: list[str] = []
    compact_rows: list[dict[str, Any]] = []
    for it in items:
        if it.category == "member_trait":
            label = f"群友:{ctx.memory.get_member_name(it.subject_id)}"
        elif it.category == "group_culture":
            label = "群特征"
        elif it.category == "persona_note":
            label = "本群角色背景"
        elif it.category == "episodic":
            label = "事件"
        else:
            label = "私聊"
        pin = "📌" if it.pinned else ""
        lines.append(f"#{it.id} {pin}[{label}] {it.content}")
        compact_rows.append({"id": it.id, "label": label, "content": it.content})

    text = "🧠 当前会话长期记忆：\n" + "\n".join(lines)
    return ToolResult(ok=True, data={"items": compact_rows}, display_text=text, llm_summary="\n".join(lines))


def _h_forget(ctx: ToolContext, _args: dict[str, Any]) -> ToolResult:
    raw = ctx.raw_args.strip().lstrip("#")
    if not raw.isdigit():
        return ToolResult(ok=False, display_text="用法：/删记忆 <记忆编号>（先发 /记忆 查看编号）", error="invalid_id")
    if ctx.scope.scope_type == "group" and not ctx.actor.has_capability("manage_memory"):
        return ToolResult(ok=False, display_text="群聊删除长期记忆需要「管理记忆」权限或管理员身份。", error="forbidden")
    deleted, new_ver = ctx.memory.forget(int(raw))
    if not deleted:
        return ToolResult(ok=False, display_text=f"当前会话未找到编号 #{raw} 的记忆。", error="not_found")
    return ToolResult(
        ok=True,
        data={"deleted_id": int(raw), "context_version": new_ver},
        display_text=f"已删除记忆 #{raw}，并已重置当前会话上下文版本（v{new_ver}），后续不会再提及。",
    )


def _h_memory_unified(ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
    action = str(args.get("action") or "list").strip().lower()
    if action == "list":
        return _h_list_memories(ctx, {"target": args.get("target") or ""})
    if action == "save_self":
        return _h_save_self_preference(ctx, {"content": args.get("content") or ""})
    if action == "save_member":
        if ctx.scope.scope_type != "group":
            return ToolResult(ok=False, display_text="私聊请使用 save_self 保存记忆。", error="wrong_scope")
        if not ctx.actor.has_capability("manage_memory"):
            return ToolResult(ok=False, display_text="记录他人特征需要管理记忆权限或管理员身份。", error="forbidden")
        return _h_remember_member(
            ctx,
            {"target": args.get("target") or "", "trait": args.get("content") or ""},
        )
    if action == "save_group":
        if ctx.scope.scope_type != "group":
            return ToolResult(ok=False, display_text="私聊不支持群记忆。", error="wrong_scope")
        if not ctx.actor.has_capability("manage_memory"):
            return ToolResult(ok=False, display_text="记录群文化需要管理记忆权限或管理员身份。", error="forbidden")
        return _h_remember_group(ctx, {"content": args.get("content") or ""})
    return ToolResult(
        ok=False,
        display_text=f"不支持的记忆操作：{action}",
        llm_summary=f"无效 action={action}，可选：list / save_self / save_member / save_group",
        error="invalid_action",
    )


def _h_group_stats(ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
    period = str(args.get("period") or ctx.raw_args or "今日").strip()
    now = time.time()
    if period in ("本周", "week", "7d"):
        since = now - 7 * 86400
        label = "近 7 天"
    else:
        today_start = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
        since = today_start
        label = "今日"

    with ctx.db.read() as conn:
        rows = conn.execute(
            """
            SELECT sender_id, MAX(sender_name) AS name, COUNT(*) AS cnt
            FROM group_messages
            WHERE scope_id = ? AND is_bot = 0 AND created_at >= ?
            GROUP BY sender_id
            ORDER BY cnt DESC
            LIMIT 10
            """,
            (ctx.scope.scope_id, since),
        ).fetchall()

    if not rows:
        msg = f"{label}本群暂无发言统计。"
        return ToolResult(ok=True, data={"period": label, "ranking": []}, display_text=msg, llm_summary=msg)

    medals = ("🥇", "🥈", "🥉")
    lines = [f"🏆 本群{label}发言榜："]
    ranking = []
    for idx, r in enumerate(rows):
        prefix = medals[idx] if idx < 3 else f"{idx + 1}."
        lines.append(f"{prefix} {r['name']}：{r['cnt']} 条")
        ranking.append({"name": str(r["name"]), "count": int(r["cnt"])})
    text = "\n".join(lines)
    return ToolResult(ok=True, data={"period": label, "ranking": ranking}, display_text=text, llm_summary=text)


def _h_fortune(ctx: ToolContext, _args: dict[str, Any]) -> ToolResult:
    today = datetime.now().strftime("%Y-%m-%d")
    seed = f"{ctx.actor.user_id}:{today}".encode("utf-8")
    digest = hashlib.sha256(seed).digest()
    level, advice = _FORTUNE_LEVELS[digest[0] % len(_FORTUNE_LEVELS)]
    score = 60 + (digest[1] % 41)
    text = f"🎋 {ctx.actor.display_name} 今日运势（{today}）：【{level} · {score}分】\n{advice}"
    return ToolResult(
        ok=True,
        data={"date": today, "level": level, "score": score, "advice": advice},
        display_text=text,
        llm_summary=f"{ctx.actor.display_name}今日运势：{level}（{score}分），{advice}",
    )


def register_builtin_tools(
    registry: ToolRegistry,
    *,
    personas_dir: Path,
    default_persona: str,
) -> None:
    """Register all Phase 1 built-in tools & commands on `registry`."""

    def _h_persona(ctx: ToolContext, _args: dict[str, Any]) -> ToolResult:
        available = list_available_personas(personas_dir)
        target = ctx.raw_args.strip()
        with ctx.db.transaction() as conn:
            row = conn.execute(
                "SELECT persona FROM scopes WHERE scope_id = ?", (ctx.scope.scope_id,)
            ).fetchone()
            current = (row["persona"] if row and row["persona"] else "") or default_persona
            if not target:
                return ToolResult(
                    ok=True,
                    display_text=f"当前人设：{current}\n可选人设：{', '.join(available) or default_persona}",
                )
            if available and target not in available:
                return ToolResult(
                    ok=False,
                    display_text=f"未找到人设「{target}」，可选：{', '.join(available)}",
                    error="persona_not_found",
                )
            conn.execute(
                "UPDATE scopes SET persona = ?, updated_at = ? WHERE scope_id = ?",
                (target, time.time(), ctx.scope.scope_id),
            )
        return ToolResult(ok=True, display_text=f"已将当前会话人设切换为：{target}")

    def _h_groups(ctx: ToolContext, _args: dict[str, Any]) -> ToolResult:
        with ctx.db.read() as conn:
            rows = conn.execute(
                "SELECT conversation_id, display_name, enabled, member_count FROM scopes WHERE scope_type = 'group' ORDER BY updated_at DESC"
            ).fetchall()
        if not rows:
            return ToolResult(ok=True, display_text="暂未同步到任何群聊。")
        lines = ["📋 已知群聊列表："]
        for r in rows:
            flag = "✅已开启" if r["enabled"] else "⏸未开启"
            lines.append(f"- {r['display_name'] or r['conversation_id']} ({r['conversation_id']}) [{flag}]")
        return ToolResult(ok=True, display_text="\n".join(lines))

    def _toggle_group(ctx: ToolContext, enable: bool) -> ToolResult:
        query = ctx.raw_args.strip()
        manage = getattr(ctx.runtime, "manage_group", None)
        if manage is not None:
            if not query and ctx.scope.scope_type == "group":
                query = ctx.scope.conversation_id
            try:
                cid, name = manage(query, enable)
            except ValueError as exc:
                return ToolResult(ok=False, display_text=str(exc), error="group_not_unique")
            action = "开启" if enable else "关闭"
            return ToolResult(ok=True, display_text=f"已{action}群聊：{name} ({cid})")
        with ctx.db.transaction() as conn:
            if not query and ctx.scope.scope_type == "group":
                target_id = ctx.scope.conversation_id
                target_name = ctx.scope.display_name or target_id
            else:
                rows = conn.execute(
                    "SELECT conversation_id, display_name FROM scopes WHERE scope_type = 'group'"
                ).fetchall()
                matches = [
                    r
                    for r in rows
                    if query == str(r["conversation_id"])
                    or (query and query.lower() in str(r["display_name"]).lower())
                ]
                if len(matches) != 1:
                    return ToolResult(
                        ok=False,
                        display_text="请指定唯一的群名或群ID（可先发 /groups 查看）。",
                        error="group_not_unique",
                    )
                target_id = str(matches[0]["conversation_id"])
                target_name = str(matches[0]["display_name"] or target_id)

            conn.execute(
                "UPDATE scopes SET enabled = ?, updated_at = ? WHERE conversation_id = ?",
                (1 if enable else 0, time.time(), target_id),
            )
        action = "开启" if enable else "关闭"
        return ToolResult(ok=True, display_text=f"已{action}群聊：{target_name} ({target_id})")

    def _h_status(ctx: ToolContext, _args: dict[str, Any]) -> ToolResult:
        with ctx.db.read() as conn:
            mem_cnt = conn.execute(
                "SELECT COUNT(*) FROM memory_items WHERE scope_id = ?", (ctx.scope.scope_id,)
            ).fetchone()[0]
            turn_cnt = conn.execute(
                "SELECT COUNT(*) FROM turns WHERE scope_id = ? AND context_version = ?",
                (ctx.scope.scope_id, ctx.scope.context_version),
            ).fetchone()[0]
            grp_cnt = conn.execute(
                "SELECT COUNT(*) FROM scopes WHERE scope_type = 'group' AND enabled = 1"
            ).fetchone()[0]
        text = (
            f"📊 运行状态\n"
            f"- Scope: {ctx.scope.scope_id} (v{ctx.scope.context_version})\n"
            f"- 本会话记忆: {mem_cnt} 条 | 当前窗口对话: {turn_cnt} 轮\n"
            f"- 已开启群数: {grp_cnt}"
        )
        return ToolResult(ok=True, display_text=text)

    specs = (
        ToolSpec(
            name="help",
            commands=("/帮助", "/help"),
            help_group="常用",
            help_usage="/帮助",
            help_desc="查看当前可用快捷指令",
            handler=_h_help,
        ),
        ToolSpec(
            name="new_session",
            commands=("/新对话", "/new"),
            help_group="常用",
            help_usage="/新对话",
            help_desc="清空当前短期上下文（保留长期记忆）",
            handler=_h_new,
        ),
        ToolSpec(
            name="memory",
            expose_to_llm=True,
            description=(
                "读写当前会话长期记忆（严格隔离，绝不跨群）："
                "list=查看本会话或某群友已保存记忆；"
                "save_self=记录当前发言人长期有效的个人偏好/习惯/背景（临时闲聊不要记）；"
                "save_member/save_group=记录群友特征或群文化（需管理记忆权限）。"
            ),
            parameters_schema={
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["list", "save_self", "save_member", "save_group"],
                        "description": "操作类型",
                    },
                    "content": {
                        "type": "string",
                        "description": "save_* 时必填：简洁的一句话记忆内容",
                    },
                    "target": {
                        "type": "string",
                        "description": "可选：list 或 save_member 时指定的群友昵称",
                    },
                },
                "required": ["action"],
                "additionalProperties": False,
            },
            handler=_h_memory_unified,
        ),
        ToolSpec(
            name="daily_fortune",
            commands=("/运势", "/fortune"),
            expose_to_llm=False,
            help_group="娱乐",
            help_usage="/运势",
            help_desc="测测今日运势",
            handler=_h_fortune,
        ),
        ToolSpec(
            name="group_stats",
            commands=("/榜单", "/群统计"),
            scopes=("group",),
            expose_to_llm=False,
            help_group="群聊",
            help_usage="/榜单 [今日|本周]",
            help_desc="查看本群发言活跃排行",
            handler=_h_group_stats,
        ),
        ToolSpec(
            name="list_memories",
            commands=("/记忆", "/memories"),
            expose_to_llm=False,
            help_group="记忆",
            help_usage="/记忆 [群友昵称]",
            help_desc="查看当前会话的长期记忆与人物特征",
            handler=_h_list_memories,
        ),
        ToolSpec(
            name="save_self_preference",
            expose_to_llm=False,
            handler=_h_save_self_preference,
        ),
        ToolSpec(
            name="remember",
            commands=("/记住", "/remember"),
            help_group="记忆",
            help_usage="/记住 <内容>",
            help_desc="置顶保存一条长期记忆",
            handler=_h_remember,
        ),
        ToolSpec(
            name="remember_member",
            commands=("/记人",),
            scopes=("group",),
            required_capability="manage_memory",
            expose_to_llm=False,
            help_group="记忆",
            help_usage="/记人 <昵称> <特征>",
            help_desc="记录某位群友在本群的特征",
            handler=_h_remember_member,
        ),
        ToolSpec(
            name="remember_group",
            commands=("/记群",),
            scopes=("group",),
            required_capability="manage_memory",
            expose_to_llm=False,
            help_group="记忆",
            help_usage="/记群 <群文化/黑话>",
            help_desc="记录本群的共同特征与内部梗",
            handler=_h_remember_group,
        ),
        ToolSpec(
            name="forget",
            commands=("/删记忆", "/forget", "/忘记"),
            help_group="记忆",
            help_usage="/删记忆 <编号>",
            help_desc="删除长期记忆并重置当前上下文版本",
            handler=_h_forget,
        ),
        ToolSpec(
            name="persona",
            commands=("/人设", "/persona"),
            admin_only=True,
            help_group="管理",
            help_usage="/人设 [名称]",
            help_desc="查看或切换当前会话人设",
            handler=_h_persona,
        ),
        ToolSpec(
            name="list_groups",
            commands=("/群列表", "/groups"),
            admin_only=True,
            help_group="管理",
            help_usage="/群列表",
            help_desc="查看已发现的所有群聊及开关状态",
            handler=_h_groups,
        ),
        ToolSpec(
            name="enable_group",
            commands=("/开群",),
            admin_only=True,
            help_group="管理",
            help_usage="/开群 [群名或群ID]",
            help_desc="开启群聊响应",
            handler=lambda ctx, _a: _toggle_group(ctx, True),
        ),
        ToolSpec(
            name="disable_group",
            commands=("/关群",),
            admin_only=True,
            help_group="管理",
            help_usage="/关群 [群名或群ID]",
            help_desc="关闭群聊响应",
            handler=lambda ctx, _a: _toggle_group(ctx, False),
        ),
        ToolSpec(
            name="status",
            commands=("/状态", "/status"),
            admin_only=True,
            help_group="管理",
            help_usage="/状态",
            help_desc="查看当前会话状态与计数",
            handler=_h_status,
        ),
    )

    for s in specs:
        registry.register(s)
