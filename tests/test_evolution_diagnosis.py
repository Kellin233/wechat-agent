"""Tests for M2: friction signal capture, offline diagnosis, double anonymization, and draft store."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Sequence

from wechat_agent.config import AgentConfig
from wechat_agent.core.session import SessionRuntime
from wechat_agent.core.tools import ToolRegistry
from wechat_agent.rsi.diagnosis import (
    EvolutionDraftStore,
    classify_risk_tier,
    collect_anonymized_signal_bundles,
    run_diagnosis_batch,
)
from wechat_agent.storage.db import Database
from wechat_agent.tools.all import register_all_tools
from wechat_agent.types import InboundEvent, LLMResponse, ToolCall


class _ScriptedProvider:
    def __init__(self, responses: list[LLMResponse]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def chat(
        self,
        *,
        instructions: str,
        messages: Sequence[dict[str, Any]],
        tools: Sequence[dict[str, Any]] = (),
        timeout_s: float = 40.0,
        session_key: str = "",
    ) -> LLMResponse:
        self.calls.append({"instructions": instructions, "messages": list(messages), "session_key": session_key})
        if self._responses:
            return self._responses.pop(0)
        return LLMResponse(content="好的")


def _make_runtime(
    tmp_path: Path,
    responses: list[LLMResponse],
    *,
    planner_provider: Any = None,
    **cfg_overrides: Any,
) -> tuple[SessionRuntime, _ScriptedProvider]:
    pdir = tmp_path / "personas"
    pdir.mkdir(parents=True, exist_ok=True)
    (pdir / "assistant.md").write_text("---\nname: 小助手\n---\n你是助手。", encoding="utf-8")
    cfg = AgentConfig(
        data_dir=tmp_path / "data",
        personas_dir=pdir,
        admin_user_id="wxid_admin",
        group_cooldown_s=0.0,
        group_hourly_cap=0,
        output_dedup_window_s=0.0,
        group_prompt_dedup_window_s=0.0,
        in_dialog_window_s=0.0,  # Keep ambient test crisp without sticky follow-up
        **cfg_overrides,
    )
    db = Database(cfg.db_path)
    prov = _ScriptedProvider(responses)
    reg = ToolRegistry()
    register_all_tools(reg, config=cfg)
    rt = SessionRuntime(
        config=cfg,
        db=db,
        provider=prov,
        registry=reg,
        planner_provider=planner_provider,
    )
    rt.sync_heartbeat(startup=True, self_nick="小助手")
    rt.set_group_enabled("g_evo@chatroom", True, display_name="测试私密群名")
    return rt, prov


class _SkipPlanner:
    def __init__(self) -> None:
        self.calls = 0

    def chat(self, **kwargs: Any) -> LLMResponse:
        self.calls += 1
        return LLMResponse(content='{"action":"skip","reason":"test_skip"}')


def _signal_kinds(rt: SessionRuntime) -> list[str]:
    with rt.db.read() as conn:
        return [
            str(r["signal_kind"])
            for r in conn.execute("SELECT signal_kind FROM feedback_events ORDER BY id ASC").fetchall()
        ]


def test_classify_risk_tier_enforces_deterministic_boundaries() -> None:
    assert classify_risk_tier(["wechat_agent/tools/core_primitives.py", "tests/test_x.py"]) == "tier1"
    assert classify_risk_tier(["wechat_agent/core/preprocess.py", "skills/group_insights.md"]) == "tier1"
    # Empty or core/admin files must NEVER be tier1
    assert classify_risk_tier([]) == "tier2"
    assert classify_risk_tier(["wechat_agent/tools/permissions.py"]) == "tier2"
    assert classify_risk_tier(["wechat_agent/tools/schedule_tools.py"]) == "tier2"
    assert classify_risk_tier(["wechat_agent/core/session.py"]) == "tier2"
    assert classify_risk_tier(["personas/klee.md"]) == "tier2"
    # Forbidden self-modification files -> tier3
    assert classify_risk_tier(["CLAUDE.md"]) == "tier3"
    assert classify_risk_tier([".env"]) == "tier3"
    assert classify_risk_tier([".github/workflows/ci.yml"]) == "tier3"
    assert classify_risk_tier(["scripts/vps_auto_deploy.sh"]) == "tier3"
    assert classify_risk_tier(["deploy/wechat-deploy.timer"]) == "tier3"


def test_runtime_captures_bug_report_tool_failure_repeat_and_ambient_complaint(tmp_path: Path) -> None:
    rt, _ = _make_runtime(
        tmp_path,
        [
            # Turn 1: triggers failing read_skill -> tool_execution_failure
            LLMResponse(
                tool_calls=(ToolCall(call_id="c1", name="read_skill", arguments={"skill_name": "nonexistent_skill"}),),
                finish_reason="tool_calls",
            ),
            LLMResponse(content="没找到这个技能呢"),
            # Turn 2: explicit bug report
            LLMResponse(content="抱歉我看看时区"),
            # Turn 3 & 4: rapid repeated request from same speaker
            LLMResponse(content="好的收到1"),
            LLMResponse(content="好的收到2"),
        ],
    )
    try:
        # 1. Tool execution failure
        rt.handle_event(
            InboundEvent("e1", "g_evo@chatroom", True, "u_real1", "真实群友张三", "@小助手 帮我查技能", True)
        )
        # 2. Explicit bug complaint
        rt.handle_event(
            InboundEvent("e2", "g_evo@chatroom", True, "u_real1", "真实群友张三", "@小助手 你的时间为什么不是东八区", True)
        )
        # 3 & 4. Rapid repeat follow-up
        rt.handle_event(
            InboundEvent("e3", "g_evo@chatroom", True, "u_real2", "真实群友李四", "@小助手 帮我查今天天气情况", True)
        )
        rt.handle_event(
            InboundEvent("e4", "g_evo@chatroom", True, "u_real2", "真实群友李四", "@小助手 帮我查今天天气情况", True)
        )
        # 5. Ambient post-reply complaint (no @, right after bot spoke)
        amb = rt.handle_event(
            InboundEvent("e5", "g_evo@chatroom", True, "u_real1", "真实群友张三", "统计错了呀", False)
        )
        assert amb.ambient_only is True

        with rt.db.read() as conn:
            kinds = [
                str(r["signal_kind"])
                for r in conn.execute("SELECT signal_kind FROM feedback_events ORDER BY id ASC").fetchall()
            ]
        assert "tool_execution_failure" in kinds
        assert "explicit_bug_report" in kinds
        assert "rapid_repeat_followup" in kinds
        assert kinds.count("explicit_bug_report") >= 2  # both @-mention and ambient complaint!
    finally:
        rt.db.close()


def test_offline_diagnosis_anonymizes_before_and_after_llm_and_dedups(tmp_path: Path) -> None:
    fake_secret = "sk-" + "z" * 24
    # Mock LLM deliberately tries to echo real nickname and secret in draft output!
    diag_json = json.dumps(
        {
            "drafts": [
                {
                    "fingerprint": "History Timezone UTC8!",
                    "classification": "L2_BUG",
                    "title": f"历史记录时间显示 UTC（真实群友张三在测试私密群名反馈）",
                    "summary": f"search_history 返回了 UTC 时间而非东八区，泄漏测试 {fake_secret}",
                    "root_cause_hypothesis": "datetime.fromtimestamp 未传 UTC+8 时区",
                    "repro_steps": "在会话中调用 search_history 观察时间戳",
                    "expected_behavior": "返回 UTC+8 北京时间",
                    "actual_behavior": "返回 UTC 时间",
                    "suspected_files": ["wechat_agent/tools/core_primitives.py", "tests/test_tz.py"],
                    "suggested_test": "构造 UTC 04:07 时间戳并断言输出 12:07",
                    "signal_ids": [1, 2],
                    "turn_refs": ["T1"],
                },
                {
                    "fingerprint": "forbidden-workflow-edit",
                    "classification": "L2_BUG",
                    "title": "修改 CI 工作流",
                    "summary": "尝试改 workflow 文件",
                    "suspected_files": [".github/workflows/ci.yml"],
                    "signal_ids": [1],
                },
            ],
            "ignored_signal_ids": [],
            "l1_notes": ["回复可以更简洁（真实群友张三）"],
        },
        ensure_ascii=False,
    )
    rt, prov = _make_runtime(tmp_path, [LLMResponse(content="已记录"), LLMResponse(content=diag_json)])
    try:
        # Trigger 1 turn + 1 ambient complaint so known_members + normalized_messages + feedback_events are populated
        rt.handle_event(
            InboundEvent("d1", "g_evo@chatroom", True, "u_real1", "真实群友张三", "@小助手 你的时间为什么不是东八区", True)
        )
        rt.handle_event(
            InboundEvent("d2", "g_evo@chatroom", True, "u_real1", "真实群友张三", "时间错了啊", False)
        )

        # Pre-LLM bundle must ALREADY replace real nickname & group name
        bundles, runtime_names = collect_anonymized_signal_bundles(rt.db)
        assert len(bundles) == 2
        bundle_dump = json.dumps(bundles, ensure_ascii=False)
        assert "真实群友张三" not in bundle_dump
        assert "测试私密群名" not in bundle_dump
        assert "真实群友张三" in runtime_names

        # Run diagnosis batch
        res1 = rt.run_evolution_diagnosis(limit=20)
        assert res1["ok"] is True
        assert res1["signalsReviewed"] == 2
        assert res1["turnsReviewed"] == 1  # the d1 @ turn + its bot reply is audited too
        assert res1["draftsCreated"] == 2
        assert "真实群友张三" not in json.dumps(res1["l1Notes"], ensure_ascii=False)

        # The mixed feedback+turn payload itself never carries identifiers.
        diag_payload = str(prov.calls[1]["messages"][-1]["content"])
        assert '"signals"' in diag_payload and '"bot_turns"' in diag_payload
        for raw in ("真实群友张三", "测试私密群名", "小助手", "g_evo@chatroom", "u_real1", "d1"):
            assert raw not in diag_payload
        with rt.db.read() as conn:
            wm = conn.execute(
                "SELECT last_message_id FROM diagnosis_watermarks WHERE scope_id = 'group:g_evo@chatroom'"
            ).fetchone()
        assert wm is not None and int(wm["last_message_id"]) > 0

        # Verify persisted drafts are strictly scrubbed and deterministically tiered
        drafts = rt.evolution_store.list_drafts()
        by_fp = {d.fingerprint: d for d in drafts}
        d_tz = by_fp["history-timezone-utc8"]
        assert d_tz.risk_tier == "tier1"
        assert d_tz.status == "pending_review"
        assert "真实群友张三" not in d_tz.title
        assert "测试私密群名" not in d_tz.title
        assert fake_secret not in d_tz.summary
        assert "[REDACTED_KEY]" in d_tz.summary

        # Tier 3 forbidden file path is forced to needs_human!
        d_forb = by_fp["forbidden-workflow-edit"]
        assert d_forb.status == "needs_human"

        # Second diagnosis run makes ZERO LLM calls (all signals already marked reviewed=1)
        calls_before = len(prov.calls)
        res2 = rt.run_evolution_diagnosis(limit=20)
        assert res2["signalsReviewed"] == 0
        assert len(prov.calls) == calls_before

        # Deduplication on identical fingerprint merges signal_ids
        merged_draft, created = rt.evolution_store.upsert_draft(
            fingerprint="history-timezone-utc8",
            classification="L2_BUG",
            title="重复上报",
            summary="重复上报",
            suspected_files=["wechat_agent/tools/core_primitives.py"],
            source_signal_ids=[99],
            scope_id="group:g_evo@chatroom",
        )
        assert created is False
        assert 99 in merged_draft.source_signal_ids
        assert merged_draft.signal_count >= 3

        # Lifecycle update & circuit breaker status
        upd = rt.evolution_store.update_draft(
            d_tz.draft_id,
            status="issue_created",
            github_issue_number=12,
            github_issue_url="https://github.com/okari12/wechat-agent/issues/12",
            reviewer_note="APPROVED_L2",
        )
        assert upd is not None and upd.status == "issue_created" and upd.github_issue_number == 12

        paused_path = rt.config.data_dir / "auto_merge_paused.json"
        paused_path.write_text(json.dumps({"paused": True, "reason": "test_rollback"}), encoding="utf-8")
        st = rt.evolution_status()
        assert st["unreviewedSignals"] == 0
        assert st["draftCounts"]["issue_created"] == 1
        assert st["circuitBreaker"]["paused"] is True
    finally:
        rt.db.close()


def test_double_reply_burst_is_recorded_once_per_pair(tmp_path: Path) -> None:
    rt, _ = _make_runtime(
        tmp_path,
        [LLMResponse(content="第一轮回答"), LLMResponse(content="第二轮回答")],
    )
    try:
        rt.handle_event(
            InboundEvent("dq1", "g_evo@chatroom", True, "u_pair", "真实群友甲", "@小助手 第一件事", True)
        )
        rt.handle_event(
            InboundEvent("dq2", "g_evo@chatroom", True, "u_pair", "真实群友甲", "@小助手 第二件事", True)
        )
        kinds = _signal_kinds(rt)
        assert kinds.count("double_reply_burst") == 1

        with rt.db.read() as conn:
            note = str(
                conn.execute(
                    "SELECT signal_note FROM feedback_events WHERE signal_kind = 'double_reply_burst'"
                ).fetchone()["signal_note"]
            )
        assert "第一轮回答" not in note and "第二件事" not in note
    finally:
        rt.db.close()


def test_multi_bubble_single_turn_does_not_trigger_double_reply(tmp_path: Path) -> None:
    reply = "今天天气真的很好，我们下午一起出去走走吧。顺便可以去超市买点水果和饮料回来！晚上大家再一起做饭吃。"
    rt, _ = _make_runtime(tmp_path, [LLMResponse(content=reply)])
    try:
        out = rt.handle_event(
            InboundEvent("mb1", "g_evo@chatroom", True, "u_bubble", "真实群友乙", "@小助手 今天安排", True)
        )
        assert len(out.outbound_ids) > 1  # one turn emitted several bubbles
        assert "double_reply_burst" not in _signal_kinds(rt)
    finally:
        rt.db.close()


def test_double_reply_needs_same_user_and_window(tmp_path: Path) -> None:
    rt, _ = _make_runtime(
        tmp_path,
        [LLMResponse(content="甲的回答"), LLMResponse(content="乙的回答")],
    )
    try:
        rt.handle_event(
            InboundEvent("du1", "g_evo@chatroom", True, "u_one", "真实群友丙", "@小助手 甲的问题", True)
        )
        rt.handle_event(
            InboundEvent("du2", "g_evo@chatroom", True, "u_two", "真实群友丁", "@小助手 乙的问题", True)
        )
        assert "double_reply_burst" not in _signal_kinds(rt)
    finally:
        rt.db.close()

    rt2, _ = _make_runtime(
        tmp_path / "boundary",
        [LLMResponse(content="超时后的回答"), LLMResponse(content="超时后的回答二")],
        double_reply_window_s=0.01,
    )
    try:
        rt2.handle_event(
            InboundEvent("dt1", "g_evo@chatroom", True, "u_same", "真实群友戊", "@小助手 早先的问题", True)
        )
        time.sleep(0.05)
        rt2.handle_event(
            InboundEvent("dt2", "g_evo@chatroom", True, "u_same", "真实群友戊", "@小助手 后来另一个问题", True)
        )
        assert "double_reply_burst" not in _signal_kinds(rt2)
    finally:
        rt2.db.close()


def test_capability_refusal_signal_is_per_turn_and_text_free(tmp_path: Path) -> None:
    rt, _ = _make_runtime(tmp_path, [LLMResponse(content="这个我确实没办法帮你下载下来，抱歉。")])
    try:
        rt.handle_event(
            InboundEvent("cr1", "g_evo@chatroom", True, "u_cap", "真实群友己", "@小助手 帮我下这个视频", True)
        )
        kinds = _signal_kinds(rt)
        assert kinds.count("capability_refusal") == 1
        with rt.db.read() as conn:
            note = str(
                conn.execute(
                    "SELECT signal_note FROM feedback_events WHERE signal_kind = 'capability_refusal'"
                ).fetchone()["signal_note"]
            )
        assert "下载" not in note and "没办法" not in note
    finally:
        rt.db.close()


def test_explicit_feature_request_requires_mention_or_alias_in_group(tmp_path: Path) -> None:
    planner = _SkipPlanner()
    rt, _ = _make_runtime(
        tmp_path,
        [LLMResponse(content="好的，我记下了")],
        planner_provider=planner,
    )
    try:
        # Explicit @ mention + suggestion intent -> one signal
        rt.handle_event(
            InboundEvent(
                "fr1", "g_evo@chatroom", True, "u_feat", "真实群友庚", "@小助手 能不能加个天气预报功能", True
            )
        )
        kinds = _signal_kinds(rt)
        assert kinds.count("explicit_feature_request") == 1

        # Recognized alias without explicit @ -> one more signal (planner skips the reply)
        rt.handle_event(
            InboundEvent(
                "fr2", "g_evo@chatroom", True, "u_feat", "真实群友庚", "小助手 能不能加个天气预报功能", False
            )
        )
        assert _signal_kinds(rt).count("explicit_feature_request") == 2

        # No mention/alias at all -> not recorded
        rt.handle_event(
            InboundEvent(
                "fr3", "g_evo@chatroom", True, "u_feat", "真实群友庚", "能不能加个天气预报功能", False
            )
        )
        assert _signal_kinds(rt).count("explicit_feature_request") == 2

        with rt.db.read() as conn:
            notes = [
                str(r["signal_note"])
                for r in conn.execute(
                    "SELECT signal_note FROM feedback_events WHERE signal_kind = 'explicit_feature_request'"
                ).fetchall()
            ]
        assert all("天气预报" not in n for n in notes)
    finally:
        rt.db.close()
