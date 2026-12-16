"""Render common Markdown as native WeChat text before splitting or packing replies."""
from __future__ import annotations

import re
from dataclasses import replace

from wechat_agent.core.loop import LoopResult

_LITERAL = re.compile(
    r"(?<!`)(?P<code>`+)(?P<body>[^`\n]+)(?P=code)"
    r'|!?\[(?P<label>[^\[\]\n]*)\]\((?P<link>https?://(?:[^()\s]|\([^()\s]*\))+)(?: "[^"]*")?\)'
    r"|https?://[^\s<>`*]+|__(?:name|main|file|init|all|class|dict|doc)__|\\(?P<escaped>[`*~_|])|\x00"
)
_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})[^`~\n]*$")
_RULE = re.compile(r"^:?-{3,}:?$")


def _marks(text: str) -> str:
    text = re.sub(r"(?<![a-zA-Z0-9])\*\*(?!\s)([^*\n]+?)(?<!\s)\*\*", r"\1", text)
    text = re.sub(r"(?<![A-Za-z0-9_*])\*(?!\s)([^*\n]+?)(?<!\s)\*(?![A-Za-z0-9_*])", r"\1", text)
    text = re.sub(r"(?<!\w)(_{1,2})(?![\s_])([^_\n]+?)(?<!\s)\1(?![\w(])", r"\2", text)
    return re.sub(r"~~(?!\s)([^~\n]+?)(?<!\s)~~", r"（已划去：\1）", text)


def _inline(line: str) -> str:
    # Keep user literals, code and URL query strings opaque during emphasis removal.
    saved = []

    def save(m: re.Match) -> str:
        value = m["body"] or m["escaped"] or m[0]
        if m["link"]:
            title = _marks(m["label"]).strip()
            value = (title + " " if title and title != m["link"] else "") + m["link"]
        saved.append(value)
        return f"\x00{len(saved) - 1}\x00"

    masked = _LITERAL.sub(save, line)
    return re.sub(r"\x00(\d+)\x00", lambda m: saved[int(m[1])], _marks(masked))


def _cells(line: str) -> list[str]:
    row = line.strip().removeprefix("|").removesuffix("|")
    parts = []
    start = 0
    for m in re.finditer(r"`[^`]*`|\\\||\|", row):
        if m[0] == "|":
            parts.append(row[start:m.start()].strip())
            start = m.end()
    return [*parts, row[start:].strip()]


def wechat_text(text: str) -> str:
    if not text or not re.search(r"[#*`~_|>]|\]\(|(?m:^[ \t]*(?:[-+] |---))", text):
        return text
    lines = text.split("\n")
    out = []
    i = 0
    while i < len(lines):
        line = lines[i]
        i += 1
        fence = _FENCE.match(line)
        if fence:
            delimiter = fence[1]
            while i < len(lines):
                raw = lines[i]
                i += 1
                if raw.strip().startswith(delimiter) and not raw.strip().strip(delimiter[0]):
                    break
                out.append(raw)
            continue
        if "|" in line and i + 1 < len(lines) and "|" in lines[i]:
            headers, rule = _cells(line), _cells(lines[i])
            if (2 <= len(headers) <= 10 and len(line) <= 160 and len(headers) == len(rule)
                    and all(_RULE.fullmatch(v) for v in rule) and len(_cells(lines[i + 1])) == len(headers)):
                i += 1
                while i < len(lines) and len(row := _cells(lines[i])) == len(headers):
                    fields = [f"{h}：{v}" if h else v for h, v in zip(headers, row)]
                    out.append("• " + _inline("，".join(fields)))
                    i += 1
                continue
        title = re.fullmatch(r" {0,3}#{1,6}[ \t]+(.+?)(?:\s+#+)?\s*", line)
        if title:
            out.append("【" + _inline(title[1]) + "】")
        elif re.fullmatch(r" {0,3}(?:-{3,}|\*{3,})\s*", line):
            out.append("────")
        else:
            line = re.sub(r"^([ \t]*)[-+*] \[([xX ])\] ", lambda m: m[1] + ("☐ " if m[2] == " " else "☑ "), line)
            line = re.sub(r"^([ \t]*)[-+*][ \t]+", r"\1• ", line)
            out.append(_inline(re.sub(r"^> +", "│ ", line)))
    rendered = "\n".join(out)
    return rendered if rendered.strip() else text


def render_reply(reply: LoopResult) -> LoopResult:
    """Keep the visible reply, quoted text and stored final turn aligned. Leave tool calls intact."""
    text = wechat_text(reply.final_text)
    items = tuple(replace(it, text=text if it.text == reply.final_text else wechat_text(it.text))
                  if it.kind in ("text", "voice") else it for it in reply.outbound_items)
    if text == reply.final_text and items == reply.outbound_items:
        return reply
    turns = reply.turn_messages
    if turns and turns[-1].get("role") == "assistant" and not turns[-1].get("tool_calls"):
        turns = (*turns[:-1], {**turns[-1], "content": text})
    return replace(reply, final_text=text, outbound_items=items, turn_messages=turns)
