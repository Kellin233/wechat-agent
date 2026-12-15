"""Local list-price accounting in billionths of a yuan. Never store prompts or media."""
import json
import logging
import math
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timedelta, timezone
from decimal import Decimal

YUAN = 10**9
BEIJING = timezone(timedelta(hours=8))
# Full-price nanoyuan per token, cached input / fresh input / output.
RATES = {"deepseek-flash": (40, 2000, 8000), "deepseek-v4-flash": (40, 2000, 8000),
         "deepseek-v4-pro": (300, 9000, 27000)}
HOLIDAYS = {f"2026-{m:02}-{d:02}" for m, start, end in (
    (1, 1, 3), (2, 15, 23), (4, 4, 6), (5, 1, 5), (6, 19, 21), (9, 25, 27), (10, 1, 7)
) for d in range(start, end + 1)}
HOLIDAYS.update(f"2027-{m:02}-{d:02}" for m, start, end in (
    (1, 1, 3), (2, 5, 13), (4, 3, 5), (5, 1, 5), (6, 9, 9), (9, 15, 15), (10, 1, 7)
) for d in range(start, end + 1))


class BudgetExceeded(RuntimeError):
    pass


def amount(value):
    n = Decimal(str(value)) * YUAN
    if not n.is_finite() or not 0 <= n <= 10**18 or n != int(n):
        raise ValueError("预算须为非负人民币金额，最多九位小数")
    return int(n)


def price(model, now, holidays=()):
    peak = (now.weekday() < 5 and (9 <= now.hour < 12 or 14 <= now.hour < 18)
            and now.date().isoformat() not in HOLIDAYS and now.date().isoformat() not in holidays)
    return tuple(x if peak else x // 2 for x in RATES.get(model, (0, 0, 0)))


def characters(text):
    return len(text) + sum(0x3400 <= ord(c) <= 0x9fff or 0xf900 <= ord(c) <= 0xfaff
                           or 0x20000 <= ord(c) <= 0x323af for c in text)


class Billing:
    def __init__(self, db, config, notify=None):
        self.db, self.notify = db, notify
        self.context = ContextVar("billing", default=("", "", ""))
        self.default = config.default_persona
        self.holidays = {d.strip() for d in config.budget_holidays.split(",")}
        self.limits = {"": (amount(config.budget_daily), amount(config.budget_monthly))}
        for group, limits in json.loads(config.group_budgets).items():
            if not group.endswith("@chatroom") or not limits or set(limits) - {"daily", "monthly"}:
                raise ValueError("群预算需要群 ID 和 daily 或 monthly")
            self.limits["group:" + group] = tuple(
                amount(limits[k]) if k in limits else None for k in ("daily", "monthly"))

    @contextmanager
    def scope(self, scope_id, persona="", event_id=""):
        token = self.context.set((scope_id, persona, event_id))
        try:
            yield
        finally:
            self.context.reset(token)

    def _balances(self, conn, scope, day):
        for key in ("", scope) if scope in self.limits and scope else ("",):
            for period, limit in zip((day, day[:7]), self.limits[key]):
                if limit is None:
                    continue
                row = conn.execute(
                    "SELECT coalesce(sum(nano),0),coalesce(sum(CASE WHEN status!='pending' THEN nano END),0) "
                    "FROM api_usage WHERE day BETWEEN ? AND ? AND (?='' OR scope_id=?)",
                    (period, period + 'Z', key, key)).fetchone()
                yield key, period, limit, row[0], row[1]

    def _alert(self, conn, key, period, threshold, limit):
        if conn.execute("INSERT OR IGNORE INTO budget_alerts VALUES(?,?,?)",
                        (period, key, threshold)).rowcount:
            reason = "剩余预算不足，已拦截请求" if threshold == 100 else "预算已使用至少 80%"
            msg = f"{key or '全局'} {period} {reason}，上限 ¥{limit / YUAN:g}"
            logging.getLogger(__name__).warning("API budget alert %s %s %d", "group" if key else "global", period, threshold)
            if self.notify:
                self.notify(msg)

    def reserve(self, kind, model, estimate, now, session_key="", *, request=None, output_rate=0):
        scope, persona, event = self.context.get()
        if session_key.startswith("offline:diagnosis:"):
            scope, persona, event = session_key.removeprefix("offline:diagnosis:"), "", ""
        scope = scope or session_key.removeprefix("planner:").removeprefix("vision:") or "system"
        day = now.date().isoformat()
        denied = False
        with self.db.transaction() as conn:
            if not persona:
                row = conn.execute("SELECT persona FROM scopes WHERE scope_id=?", (scope,)).fetchone()
                persona = (row and row[0]) or self.default
            # An interrupted request may have reached the supplier. Retain the estimate.
            conn.execute("UPDATE api_usage SET status='uncertain' WHERE status='pending' AND started<?",
                         (now.timestamp() - 600,))
            balances = list(self._balances(conn, scope, day))
            if output_rate:
                available = min(cap - used for _, _, cap, used, _ in balances)
                maximum = max(64, min(8192, (available - estimate) // output_rate))
                request["max_tokens"] = maximum
                estimate += maximum * output_rate
            for key, period, cap, used, _ in balances:
                if used >= cap or used + estimate > cap:
                    self._alert(conn, key, period, 100, cap)
                    denied = True
            if not denied:
                return conn.execute(
                    "INSERT INTO api_usage(started,day,scope_id,persona,event_id,kind,model,nano,status) "
                    "VALUES(?,?,?,?,?,?,?,?,'pending')",
                    (now.timestamp(), day, scope, persona, event, kind, model, estimate)).lastrowid
        raise BudgetExceeded("Insufficient API budget")

    def settle(self, ticket, cost, status, inputs=0, cached=0, outputs=0, units=0):
        with self.db.transaction() as conn:
            conn.execute("UPDATE api_usage SET nano=?,status=?,inputs=?,cached=?,outputs=?,units=? WHERE id=?",
                         (cost, status, inputs, cached, outputs, units, ticket))
            scope, day = conn.execute("SELECT scope_id,day FROM api_usage WHERE id=?", (ticket,)).fetchone()
            for key, period, cap, _, spent in self._balances(conn, scope, day):
                if cap and spent * 5 >= cap * 4:
                    self._alert(conn, key, period, 80, cap)

    def unpriced(self, model, session_key, send):
        ticket = self.reserve("chat", model, 0, datetime.now(BEIJING), session_key)
        try:
            response = send()
        except Exception:
            self.settle(ticket, 0, "uncertain")
            raise
        self.settle(ticket, 0, "unpriced", inputs=response.input_tokens, outputs=response.output_tokens)
        return response

    def chat(self, body, session_key, send):
        model = body["model"]
        now = datetime.now(BEIJING)
        hit, fresh, output = price(model, now, self.holidays)
        payload = json.dumps(body, ensure_ascii=False)
        # Reserve a UTF-8 upper estimate and bound generation to the available budget.
        size = len(payload.encode()) + 128
        ticket = self.reserve("chat", model, size * fresh, now, session_key, request=body, output_rate=output)
        estimate = size * fresh + body.get("max_tokens", 0) * output
        try:
            data = send()
        except Exception as exc:
            rejected = getattr(exc, "rejected", False)
            self.settle(ticket, 0 if rejected else estimate, "rejected" if rejected else "uncertain")
            raise
        usage = data.get("usage") or {}
        cached = usage.get("prompt_cache_hit_tokens", (usage.get("prompt_tokens_details") or {}).get("cached_tokens"))
        known = all(usage.get(k) is not None for k in ("prompt_tokens", "completion_tokens")) and cached is not None
        inputs = int(usage["prompt_tokens"]) if usage.get("prompt_tokens") is not None else math.ceil(len(payload) * .7)
        outputs = usage.get("completion_tokens")
        if outputs is None:
            outputs = math.ceil(len(json.dumps(data.get("choices"), ensure_ascii=False)) * .7)
        cached = max(0, min(inputs, int(cached or 0)))
        cost = cached * hit + (inputs - cached) * fresh + int(outputs) * output
        self.settle(ticket, cost, ("reported" if known else "estimated") if output else "unpriced",
                    inputs, cached, int(outputs))
        return data

    def speech(self, kind, model, units, send):
        rate = 100000 if kind == "tts" else 220000
        estimate = math.ceil(units * rate)
        ticket = self.reserve(kind, model, estimate, datetime.now(BEIJING))
        try:
            data = send()
        except Exception as exc:
            rejected = str(exc).startswith("HTTP 4")
            self.settle(ticket, 0 if rejected else estimate, "rejected" if rejected else "uncertain")
            raise
        usage = data.get("usage") or {}
        actual = usage.get("characters" if kind == "tts" else "duration")
        try:
            if actual is not None:
                value = float(actual)
                if not math.isfinite(value) or value <= 0:
                    raise ValueError
                units = value
        except (ValueError, TypeError):
            actual = None
        self.settle(ticket, math.ceil(units * rate), "reported" if actual is not None else "estimated", units=units)
        return data

    def report(self, period, dimension="", limit=15):
        column = {"": "model", "会话": "scope_id", "人设": "persona", "日期": "day",
                  "消息": "event_id"}[dimension]
        with self.db.read() as conn:
            rows = conn.execute(f"""
                SELECT {column} AS label, count(*) AS calls, sum(nano) AS cost,
                    sum(inputs) AS tokens, sum(cached) AS hits, sum(outputs) AS generated,
                    sum(CASE WHEN kind='tts' THEN units ELSE 0 END) AS chars,
                    sum(CASE WHEN kind='asr' THEN units ELSE 0 END) AS seconds,
                    sum(CASE WHEN status='reported' THEN nano ELSE 0 END) AS reported,
                    sum(status='unpriced') AS unknown, sum(status='rejected') AS rejected,
                    sum(status IN ('pending','uncertain')) AS pending
                FROM api_usage WHERE day BETWEEN ? AND ? GROUP BY {column} ORDER BY cost DESC
            """, (period, period + "Z")).fetchall()
        def total(key):
            return sum(r[key] for r in rows)
        cost = total("cost")
        cap = self.limits[""][0 if len(period) == 10 else 1]
        lines = [f"{period} 标价合计 ¥{cost / YUAN:.6f} / ¥{cap / YUAN:g}",
                 f"按返回用量 ¥{total('reported') / YUAN:.6f}，估算含预留 ¥{(cost-total('reported')) / YUAN:.6f}",
                 f"输入 {total('tokens')}（命中 {total('hits')}），输出 {total('generated')} tokens",
                 f"合成 {total('chars'):g} 字符，转写 {total('seconds'):g} 秒",
                 f"未定价 {total('unknown')}，待确认 {total('pending')}，拒绝 {total('rejected')} 次"]
        for r in rows[:limit]:
            label = r["label"] or "后台"
            limits = self.limits.get(label) if dimension == "会话" else None
            ceiling = limits[0 if len(period) == 10 else 1] if limits else None
            suffix = f" / ¥{ceiling/YUAN:g}" if ceiling is not None else ""
            lines.append(f"{label} · {r['calls']} 次 · ¥{r['cost']/YUAN:.6f}{suffix}")
        if len(rows) > limit:
            lines.append(f"仅列费用最高的 {limit} 项，合计包含全部。")
        return "\n".join(lines)

    def command(self, text):
        args = text.split()[1:]
        day = datetime.now(BEIJING).date().isoformat()
        if not args:
            return self.report(day) + "\n\n" + self.report(day[:7])
        if len(args) > 2 or args[0] not in ("今天", "本月") or (
                len(args) == 2 and args[1] not in ("会话", "人设", "日期", "消息")):
            return "用法 /费用 [今天|本月] [会话|人设|日期|消息]"
        return self.report(day if args[0] == "今天" else day[:7], args[1] if len(args) == 2 else "")
