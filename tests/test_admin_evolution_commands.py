"""Issue #11: admin DM self-evolution control commands (/升级, /体检, /进化状态)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Sequence

from wechat_agent.config import AgentConfig
from wechat_agent.core.session import SessionRuntime
from wechat_agent.core.tools import ToolRegistry
from wechat_agent.storage.db import Database
from wechat_agent.tools.all import register_all_tools
from wechat_agent.types import Actor, InboundEvent, LLMResponse, Scope

ADMIN = "wxid_admin"
GUEST = "wxid_guest"
GROUP = "g_evo@chatroom"
CORE_VERBS = {
    "inspect_media",
    "memory",
    "read_skill",
    "read_url",
    "reminder",
    "search_history",
    "send_sticker",
    "web_search",
}
NEW_COMMANDS = {"upgrade_feature", "evolution_checkup", "evolution_status_report"}


class _ScriptedProvider:
    def __init__(self, responses: Sequence[Any] = ()) -> None:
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
        self.calls.append(
            {
                "instructions": instructions,
                "messages": list(messages),
                "tools": tuple(tools),
                "session_key": session_key,
            }
        )
        if self._responses:
            item = self._responses.pop(0)
            if isinstance(item, Exception):
                raise item
            return item
        return LLMResponse(content="好的")


def _make_runtime(
    tmp_path: Path,
    *,
    responses: Sequence[Any] = (),
    planner_provider: Any = None,
) -> tuple[SessionRuntime, _ScriptedProvider]:
    pdir = tmp_path / "personas"
    pdir.mkdir(parents=True, exist_ok=True)
    (pdir / "assistant.md").write_text("---\nname: 小助手\n---\n你是助手。", encoding="utf-8")
    cfg = AgentConfig(
        data_dir=tmp_path / "data",
        personas_dir=pdir,
        admin_user_id=ADMIN,
        group_cooldown_s=0.0,
        group_hourly_cap=0,
        output_dedup_window_s=0.0,
        group_prompt_dedup_window_s=0.0,
        in_dialog_window_s=0.0,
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
    rt.set_group_enabled(GROUP, True, display_name="测试私密群名")
    return rt, prov


def _dm(rt: SessionRuntime, event_id: str, sender: str, text: str) -> Any:
    return rt.handle_event(
        InboundEvent(
            event_id=event_id,
            conversation_id=sender,
            is_group=False,
            sender_id=sender,
            sender_name="管理员" if sender == ADMIN else "普通用户",
            text=text,
        )
    )


def _group_cmd(rt: SessionRuntime, event_id: str, sender: str, text: str) -> Any:
    return rt.handle_event(
        InboundEvent(
            event_id=event_id,
            conversation_id=GROUP,
            is_group=True,
            sender_id=sender,
            sender_name="管理员" if sender == ADMIN else "普通用户",
            text=text,
            mentioned=True,
        )
    )


def _unreviewed_feedback(rt: SessionRuntime, event_id: str = "sig-1") -> None:
    with rt.db.transaction() as conn:
        conn.execute(
            """
            INSERT INTO feedback_events (scope_id, event_id, actor_id, signal_kind, signal_note, reviewed, created_at)
            VALUES (?, ?, 'u1', 'explicit_bug_report', 'explicit_user_pushback', 0, ?)
            """,
            (f"group:{GROUP}", event_id, time.time()),
        )


def test_admin_dm_upgrade_creates_pending_feature_draft_without_echoing_text(tmp_path: Path) -> None:
    rt, prov = _make_runtime(tmp_path)
    try:
        request = "增加按关键词归档历史消息的功能"
        out = _dm(rt, "up-1", ADMIN, f"/升级 {request}")
        assert out.reply_text
        texts = out.reply_text
        assert "draft-" in texts
        assert "新建" in texts
        assert request not in texts
        assert "pending_review" in texts

        drafts = rt.evolution_store.list_drafts()
        assert len(drafts) == 1
        draft = drafts[0]
        assert draft.classification == "L3_FEATURE"
        assert draft.status == "pending_review"
        assert draft.suspected_files == ()
        assert draft.fingerprint.startswith("feature-")
        assert draft.title and draft.summary
        assert prov.calls == []  # side-channel command never calls the LLM
    finally:
        rt.db.close()


def test_upgrade_alias_and_repeated_request_merge_into_one_draft(tmp_path: Path) -> None:
    rt, _ = _make_runtime(tmp_path)
    try:
        first = _dm(rt, "up-2", ADMIN, "/升级 增加天气查询功能")
        second = _dm(rt, "up-3", ADMIN, "/提需求 增加天气查询功能")
        assert "新建" in first.reply_text
        assert "合并" in second.reply_text

        drafts = rt.evolution_store.list_drafts()
        assert len(drafts) == 1
        draft_id = drafts[0].draft_id
        assert draft_id in first.reply_text
        assert draft_id in second.reply_text
        assert drafts[0].classification == "L3_FEATURE"
        assert drafts[0].status == "pending_review"
    finally:
        rt.db.close()


def test_upgrade_empty_text_returns_usage_without_writing(tmp_path: Path) -> None:
    rt, _ = _make_runtime(tmp_path)
    try:
        for idx, cmd in enumerate(("/升级", "/提需求")):
            out = _dm(rt, f"up-empty-{idx}", ADMIN, cmd)
            assert "用法" in out.reply_text
            assert rt.evolution_store.list_drafts() == []
    finally:
        rt.db.close()


def test_upgrade_rejects_oversized_text_without_writing(tmp_path: Path) -> None:
    rt, _ = _make_runtime(tmp_path)
    try:
        out = _dm(rt, "up-long", ADMIN, "/升级 " + ("长" * 501))
        assert "过长" in out.reply_text or "最多" in out.reply_text
        assert rt.evolution_store.list_drafts() == []
    finally:
        rt.db.close()


def test_upgrade_scrubs_secrets_before_draft_persistence(tmp_path: Path) -> None:
    secret = "sk-" + "X" * 24
    wxid = "wxid_" + "syntheticupgrade"
    phone = "138" + "00138000"
    url_token = "SYNTHTOKENVALUE"
    nickname = "真实昵称甲"
    rt, _ = _make_runtime(tmp_path)
    try:
        with rt.db.transaction() as conn:
            conn.execute(
                "INSERT INTO known_members (scope_id, user_id, display_name, aliases_json, last_seen_at) "
                "VALUES (?, 'u1', ?, '[]', ?)",
                (f"group:{GROUP}", nickname, time.time()),
            )
        request = (
            f"增加导出功能{wxid}紧贴中文 说明{secret}紧贴中文 "
            f"联系{phone} 详情https://example.com/x?token={url_token} 反馈人{nickname}"
        )
        out = _dm(rt, "up-secret", ADMIN, f"/升级 {request}")
        for token in (secret, wxid, phone, url_token, nickname):
            assert token not in out.reply_text

        draft = rt.evolution_store.list_drafts()[0]
        dumped = json.dumps(draft.to_dict(), ensure_ascii=False)
        for token in (secret, wxid, phone, url_token, nickname):
            assert token not in dumped
        assert "[REDACTED_KEY]" in dumped
        assert "[REDACTED_WXID]" in dumped
        assert "[REDACTED_PHONE]" in dumped
        assert "[群友]" in dumped
        assert "https://example.com/x" in dumped
    finally:
        rt.db.close()


def test_evolution_status_scrubs_titles_with_known_names_and_contacts(tmp_path: Path) -> None:
    nickname = "真实昵称甲"
    phone = "139" + "00139000"
    secret = "sk-" + "Y" * 24
    wxid = "wxid_" + "syntheticstatus"
    rt, _ = _make_runtime(tmp_path)
    try:
        with rt.db.transaction() as conn:
            conn.execute(
                "INSERT INTO known_members (scope_id, user_id, display_name, aliases_json, last_seen_at) "
                "VALUES (?, 'u2', ?, '[]', ?)",
                (f"group:{GROUP}", nickname, time.time()),
            )
        rt.evolution_store.upsert_draft(
            fingerprint="status-leak",
            classification="L2_BUG",
            title=f"功能{wxid}紧贴{nickname}{phone}{secret}",
            summary="合成标题",
            suspected_files=["wechat_agent/core/session.py"],
        )
        out = _dm(rt, "status-leak", ADMIN, "/进化状态")
        text = out.reply_text
        for token in (nickname, phone, secret, wxid):
            assert token not in text
        assert "[REDACTED_WXID]" in text
        assert "[REDACTED_PHONE]" in text
        assert "[群友]" in text
    finally:
        rt.db.close()


def test_non_admin_dm_is_rejected_for_all_three_commands(tmp_path: Path) -> None:
    rt, prov = _make_runtime(tmp_path)
    try:
        for idx, cmd in enumerate(
            ("/升级 增加功能", "/提需求 增加功能", "/体检", "/诊断", "/进化状态")
        ):
            out = _dm(rt, f"guest-{idx}", GUEST, cmd)
            assert "仅超级管理员" in out.reply_text
        assert rt.evolution_store.list_drafts() == []
        assert prov.calls == []
    finally:
        rt.db.close()


def test_admin_group_is_rejected_for_all_three_commands(tmp_path: Path) -> None:
    rt, prov = _make_runtime(tmp_path)
    try:
        for idx, cmd in enumerate(
            ("/升级 增加功能", "/提需求 增加功能", "/体检", "/诊断", "/进化状态")
        ):
            out = _group_cmd(rt, f"grp-{idx}", ADMIN, cmd)
            assert "不支持在当前会话类型中使用" in out.reply_text
        assert rt.evolution_store.list_drafts() == []
        assert prov.calls == []
    finally:
        rt.db.close()


def test_checkup_calls_runtime_diagnosis_once_with_no_tools(tmp_path: Path) -> None:
    diag_json = json.dumps(
        {
            "drafts": [
                {
                    "fingerprint": "checkup-draft",
                    "classification": "L2_BUG",
                    "title": "体检命中的缺陷",
                    "summary": "离线诊断发现的问题",
                    "suspected_files": ["wechat_agent/core/session.py"],
                    "signal_ids": [1],
                }
            ],
            "ignored_signal_ids": [],
            "l1_notes": [],
        },
        ensure_ascii=False,
    )
    planner = _ScriptedProvider([LLMResponse(content=diag_json)])
    rt, prov = _make_runtime(tmp_path, planner_provider=planner)
    try:
        _unreviewed_feedback(rt)
        out = _dm(rt, "checkup-1", ADMIN, "/体检")
        assert "处理信号：1" in out.reply_text
        assert "新建草稿：1" in out.reply_text
        assert "draft-" in out.reply_text
        # Human-readable Chinese title and problem summary must appear directly in /体检 reply
        assert "体检命中的缺陷" in out.reply_text
        assert "离线诊断发现的问题" in out.reply_text
        assert len(planner.calls) == 1
        assert planner.calls[0]["tools"] == ()
        assert prov.calls == []
        drafts = rt.evolution_store.list_drafts()
        assert len(drafts) == 1
        # Inspecting full detail by draft ID works via /体检 <draft_id>
        detail = _dm(rt, "checkup-detail", ADMIN, f"/体检 {drafts[0].draft_id}")
        assert "草稿详情" in detail.reply_text
        assert "体检命中的缺陷" in detail.reply_text
        assert "离线诊断发现的问题" in detail.reply_text
    finally:
        rt.db.close()


def test_checkup_alias_and_no_signals_makes_zero_llm_calls(tmp_path: Path) -> None:
    planner = _ScriptedProvider()
    rt, _ = _make_runtime(tmp_path, planner_provider=planner)
    try:
        out = _dm(rt, "checkup-empty", ADMIN, "/诊断")
        assert "处理信号：0" in out.reply_text
        assert planner.calls == []
    finally:
        rt.db.close()


def test_checkup_uses_same_scan_limit_as_scheduled_diagnosis(
    tmp_path: Path, monkeypatch: Any
) -> None:
    rt, _ = _make_runtime(tmp_path)
    captured: dict[str, Any] = {}

    def fake_diagnosis(*, limit: int = 20) -> dict[str, Any]:
        captured["limit"] = limit
        return {
            "ok": True,
            "signalsReviewed": 0,
            "draftsCreated": 0,
            "draftsUpdated": 0,
            "draftIds": [],
        }

    monkeypatch.setattr(rt, "run_evolution_diagnosis", fake_diagnosis)
    try:
        out = _dm(rt, "checkup-limit", ADMIN, "/体检")
        assert "处理信号：0" in out.reply_text
        assert captured == {"limit": 25}
    finally:
        rt.db.close()


def test_evolution_status_reports_counts_top5_and_circuit_breaker(tmp_path: Path) -> None:
    rt, prov = _make_runtime(tmp_path)
    try:
        for i in range(7):
            rt.evolution_store.upsert_draft(
                fingerprint=f"queue-{i}",
                classification="L2_BUG",
                title=f"排队草稿{i}",
                summary="合成的排队草稿",
                suspected_files=["wechat_agent/core/session.py"],
            )
        created_draft, _ = rt.evolution_store.upsert_draft(
            fingerprint="created-1",
            classification="L2_BUG",
            title="已建单草稿",
            summary="合成的不在待审队列",
            suspected_files=["wechat_agent/core/session.py"],
        )
        rt.evolution_store.update_draft(created_draft.draft_id, status="issue_created")
        _unreviewed_feedback(rt, event_id="sig-status")

        paused_file = rt.config.data_dir / "auto_merge_paused.json"
        paused_file.write_text(
            json.dumps({"paused": True, "reason": "synthetic_pause"}), encoding="utf-8"
        )

        out = _dm(rt, "status-1", ADMIN, "/进化状态")
        text = out.reply_text
        assert "未审信号：1" in text
        assert "pending_review" in text and "issue_created" in text
        assert "已暂停" in text
        assert "synthetic_pause" in text
        assert "已建单草稿" not in text
        assert sum(f"排队草稿{i}" in text for i in range(7)) == 5
        assert prov.calls == []
    finally:
        rt.db.close()


def test_new_commands_are_not_in_llm_schema_and_core_verbs_are_unchanged(tmp_path: Path) -> None:
    rt, _ = _make_runtime(tmp_path)
    try:
        for scope in (
            Scope("dm", f"dm:{ADMIN}", ADMIN),
            Scope("group", f"group:{GROUP}", GROUP),
        ):
            for actor in (
                Actor(kind="user", user_id=ADMIN, display_name="管理员", is_admin=True),
                Actor(kind="user", user_id=GUEST, display_name="普通用户", is_admin=False),
            ):
                visible = {
                    t["function"]["name"]
                    for t in rt.registry.llm_tool_schemas(scope=scope, actor=actor, db=rt.db)
                }
                assert visible == CORE_VERBS
                assert not (visible & NEW_COMMANDS)
    finally:
        rt.db.close()
