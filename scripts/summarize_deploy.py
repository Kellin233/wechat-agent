#!/usr/bin/env python3
"""Generate a concise, plain-Chinese release note for WeChat admin deploy alerts.

Reads the git commit log + compact diff from the staging repository and asks the
configured OpenAI-compatible LLM (from `.env`) to summarize what changed in
plain Chinese suitable for reading on a phone — no English filenames, no raw
git subjects, no code jargon. Falls back cleanly if the LLM is unavailable.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import httpx


def _load_env_map(env_file: Path | None) -> dict[str, str]:
    out: dict[str, str] = {}
    if env_file is None or not env_file.is_file():
        return out
    for raw in env_file.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def _git(repo: Path, *args: str) -> str:
    try:
        res = subprocess.run(
            ["git", "-C", str(repo), *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
            check=False,
        )
        return (res.stdout or "").strip()
    except Exception:
        return ""


def _collect_git_context(repo: Path, prev_sha: str, new_sha: str) -> tuple[str, str]:
    has_prev = bool(prev_sha) and bool(_git(repo, "cat-file", "-t", f"{prev_sha}^{{commit}}"))
    if has_prev:
        commits = _git(repo, "log", "--no-merges", "--pretty=format:- %s%n%b", f"{prev_sha}..{new_sha}")
        diff_stat = _git(repo, "diff", "--stat", f"{prev_sha}..{new_sha}")
        diff_body = _git(repo, "diff", "-U1", "--no-color", f"{prev_sha}..{new_sha}")
    else:
        commits = _git(repo, "log", "-1", "--pretty=format:- %s%n%b", new_sha)
        diff_stat = _git(repo, "show", "--stat", "--format=", new_sha)
        diff_body = _git(repo, "show", "-U1", "--no-color", "--format=", new_sha)
    ctx = "\n\n".join(
        part
        for part in (
            f"【提交记录】\n{commits[:1500]}" if commits else "",
            f"【改动统计】\n{diff_stat[:800]}" if diff_stat else "",
            f"【核心差异片段】\n{diff_body[:3200]}" if diff_body else "",
        )
        if part
    )
    return commits.splitlines()[0].lstrip("- ").strip() if commits else "", ctx


def summarize_with_llm(
    git_context: str,
    *,
    base_url: str,
    api_key: str,
    model: str,
    timeout_s: float = 12.0,
) -> str:
    if not git_context or not base_url or not api_key or not model:
        return ""
    prompt = (
        "你是微信机器人的更新播报助手。请根据下面的代码改动，写一段给群主在手机微信里一眼看懂的中文更新总结。\n"
        "严格要求：\n"
        "1. 全程使用自然大白话中文，禁止出现英文文件名（如 .py/.sh）、函数名、变量名、Git 术语或代码片段。\n"
        "2. 严格按以下两行输出，总字数不超过 160 字：\n"
        "• 本次改了什么：用 1-2 句话讲清楚修了什么毛病或新增了什么功能\n"
        "• 体验变化：用 1 句话讲清楚群聊或私聊里能实际感受到的变化\n\n"
        f"{git_context}"
    )
    url = base_url.rstrip("/") + "/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "temperature": 0.2,
        "max_tokens": 260,
        "messages": [
            {"role": "system", "content": "你只输出简洁、准确的中文更新要点，不带任何开场白或 Markdown 代码块。"},
            {"role": "user", "content": prompt},
        ],
    }
    try:
        with httpx.Client(timeout=timeout_s, trust_env=False) as client:
            resp = client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
            text = (
                (((data.get("choices") or [{}])[0].get("message") or {}).get("content")) or ""
            ).strip()
            return text[:400]
    except Exception:
        return ""


def build_deploy_message(
    *,
    repo: Path,
    prev_sha: str,
    new_sha: str,
    env_file: Path | None,
    test_summary: str,
    adapter_changed: bool,
) -> str:
    short_new = (new_sha or "")[:7] or "unknown"
    first_subject, git_ctx = _collect_git_context(repo, prev_sha, new_sha)
    env_map = _load_env_map(env_file)
    base_url = env_map.get("OPENAI_BASE_URL") or os.getenv("OPENAI_BASE_URL", "")
    api_key = env_map.get("OPENAI_API_KEY") or os.getenv("OPENAI_API_KEY", "")
    model = (
        env_map.get("AGENT_PLANNER_MODEL")
        or env_map.get("OPENAI_MODEL")
        or os.getenv("AGENT_PLANNER_MODEL")
        or os.getenv("OPENAI_MODEL", "")
    )

    llm_summary = summarize_with_llm(
        git_ctx,
        base_url=base_url,
        api_key=api_key,
        model=model,
    )

    lines = [f"✅ Bot 已自动更新上线（{short_new}）"]
    if llm_summary:
        lines.append(llm_summary)
    else:
        lines.append(f"• 本次更新：{first_subject or '例行优化与修复'}")
    if test_summary:
        lines.append(f"• 运行状态：线上自检通过（{test_summary}），服务正常在线。")
    else:
        lines.append("• 运行状态：服务已重启并正常在线。")
    if adapter_changed:
        lines.append("⚠️ 提醒：本次包含 Windows 端适配改动，需同步虚拟机后生效。")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True)
    parser.add_argument("--prev", default="")
    parser.add_argument("--new", required=True)
    parser.add_argument("--env-file", default="")
    parser.add_argument("--test-summary", default="")
    parser.add_argument("--adapter-changed", action="store_true")
    args = parser.parse_args()

    msg = build_deploy_message(
        repo=Path(args.repo),
        prev_sha=args.prev,
        new_sha=args.new,
        env_file=Path(args.env_file) if args.env_file else None,
        test_summary=args.test_summary,
        adapter_changed=bool(args.adapter_changed),
    )
    sys.stdout.write(msg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
