"""Tests for deterministic group-chat conversational bubble splitting.

Covers the pure splitter plus its SessionRuntime integration: a long group reply is
enqueued as 2~3 ordered text bubbles, while history/silver rows keep exactly one
full-length assistant reply.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import pytest

from wechat_agent.config import AgentConfig
from wechat_agent.core.bubbles import (
    BUBBLE_MAX_BUBBLES,
    BUBBLE_MIN_TOTAL_CHARS,
    split_conversational_bubbles,
)
from wechat_agent.core.session import SessionRuntime
from wechat_agent.core.tools import ToolRegistry
from wechat_agent.storage.db import Database
from wechat_agent.tools.all import register_all_tools
from wechat_agent.types import InboundEvent, LLMResponse, ToolCall

LONG_THREE = (
    "今天下午的会议改到三点了。"
    "记得提前十分钟到会议室准备材料！"
    "另外把上周的进度报告也带上。"
)
LONG_TWO = (
    "这家店的牛肉面味道真的很不错，汤头浓郁面条筋道。"
    "下次我们一起去试试看吧，我请你吃！"
)
FIVE_SENTENCES = (
    "第一句话在这里。"
    "第二句话也在这里。"
    "第三句话还在这里。"
    "第四句话继续在这里。"
    "第五句话最后在这里。"
)
SHORT_FRAGMENT_FIRST = (
    "嗯。"
    "今天下午的会议改到三点了，记得提前十分钟到会议室准备材料！"
    "另外把上周的进度报告也带上。"
)
NO_PUNCTUATION = "这是一个完全没有句末标点但是长度已经超过四十个字符的中文句子用来测试不拆分的情况"

CODE_TEXT = (
    "这个问题的原因其实很简单。核心逻辑就在下面这段代码里。\n"
    "```python\nprint('hello')\n```\n"
    "你照着改一下应该就可以了。"
)
LIST_TEXT = (
    "今天要做的事情大概有这些。第一项是把报告写完。\n"
    "- 整理本周数据\n"
    "- 准备下周计划\n"
    "做完记得发给我看看！"
)
NUMBERED_LIST_TEXT = (
    "今天的安排大概是这样子。第一项先写报告。\n"
    "1. 整理本周数据\n"
    "2. 准备下周计划\n"
    "做完记得发给我看看！"
)
URL_TEXT = (
    "你可以先看看这个链接里面的说明。"
    "https://example.com/docs 写得很清楚。"
    "看完再回来跟我说说你的想法！"
)
PREFIX_TEXT = "📊 今日群聊播报：今天大家聊得很热闹。下午还一起讨论了新项目。明天大家继续保持这个节奏！"


class ScriptedProvider:
    def __init__(self, responses: Sequence[LLMResponse] = ()) -> None:
        self._responses = list(responses)
        self.calls = 0

    def chat(
        self,
        *,
        instructions: str,
        messages: Sequence[dict[str, Any]],
        tools: Sequence[dict[str, Any]] = (),
        timeout_s: float = 40.0,
        session_key: str = "",
    ) -> LLMResponse:
        self.calls += 1
        if self._responses:
            return self._responses.pop(0)
        return LLMResponse(content="OK")


def _make_rt(
    tmp_path: Path,
    responses: Sequence[LLMResponse] = (),
    *,
    default_persona: str = "assistant",
) -> SessionRuntime:
    pdir = tmp_path / "personas"
    pdir.mkdir(parents=True)
    (pdir / "assistant.txt").write_text("测试助手", encoding="utf-8")
    (pdir / "klee.txt").write_text("可莉人设", encoding="utf-8")
    cfg = AgentConfig(
        data_dir=tmp_path / "data",
        personas_dir=pdir,
        admin_user_id="wxid_admin",
        default_persona=default_persona,
        group_cooldown_s=0.0,
    )
    db = Database(cfg.db_path)
    reg = ToolRegistry()
    register_all_tools(reg, config=cfg)
    return SessionRuntime(config=cfg, db=db, provider=ScriptedProvider(responses), registry=reg)


def _group_event(event_id: str, text: str, *, sender: str = "wxid_guest") -> InboundEvent:
    return InboundEvent(
        event_id=event_id,
        conversation_id="g1@chatroom",
        is_group=True,
        sender_id=sender,
        sender_name="alice",
        text=text,
        mentioned=True,
    )


def _drain_outbound(rt: SessionRuntime) -> list[dict[str, Any]]:
    cmds: list[dict[str, Any]] = []
    while True:
        cmd = rt.poll_next_outbound(wait_seconds=0.0)
        if cmd is None:
            return cmds
        cmds.append(cmd)
        assert rt.ack_outbound(cmd["id"], ok=True) is True


def test_fixture_texts_meet_bubble_thresholds() -> None:
    assert len(LONG_THREE.strip()) >= BUBBLE_MIN_TOTAL_CHARS
    assert len(LONG_TWO.strip()) >= BUBBLE_MIN_TOTAL_CHARS
    for text in (CODE_TEXT, LIST_TEXT, NUMBERED_LIST_TEXT, URL_TEXT, PREFIX_TEXT):
        assert len(text.strip()) >= BUBBLE_MIN_TOTAL_CHARS


def test_split_into_two_and_three_bubbles() -> None:
    assert split_conversational_bubbles(LONG_TWO) == [
        "这家店的牛肉面味道真的很不错，汤头浓郁面条筋道。",
        "下次我们一起去试试看吧，我请你吃！",
    ]
    assert split_conversational_bubbles(LONG_THREE) == [
        "今天下午的会议改到三点了。",
        "记得提前十分钟到会议室准备材料！",
        "另外把上周的进度报告也带上。",
    ]


def test_split_caps_at_max_bubbles() -> None:
    bubbles = split_conversational_bubbles(FIVE_SENTENCES)
    assert len(bubbles) == BUBBLE_MAX_BUBBLES == 3
    assert bubbles[0] == "第一句话在这里。"
    assert bubbles[1] == "第二句话也在这里。"
    # Remaining sentences are folded into the final bubble without loss.
    assert bubbles[2] == "第三句话还在这里。第四句话继续在这里。第五句话最后在这里。"
    assert "".join(bubbles) == FIVE_SENTENCES
    # The global 3-bubble cap cannot be raised by a caller-supplied value.
    assert len(split_conversational_bubbles(FIVE_SENTENCES, max_bubbles=10)) == 3


def test_short_fragment_is_merged_not_emitted_alone() -> None:
    bubbles = split_conversational_bubbles(SHORT_FRAGMENT_FIRST)
    assert bubbles == [
        "嗯。今天下午的会议改到三点了，记得提前十分钟到会议室准备材料！",
        "另外把上周的进度报告也带上。",
    ]


def test_no_sentence_boundary_or_too_short_stays_single() -> None:
    assert split_conversational_bubbles(NO_PUNCTUATION) == [NO_PUNCTUATION]
    short = "短回复。"
    assert split_conversational_bubbles(short) == [short]
    assert split_conversational_bubbles("") == []


def test_blank_line_splitting_preserves_content() -> None:
    text = (
        "第一段内容写在这里，这里再补几个字凑够长度。\n\n"
        "第二段内容写在这里，这里也再补几个字凑够长度！"
    )
    bubbles = split_conversational_bubbles(text)
    assert len(bubbles) == 2
    assert "".join(bubbles) == text.replace("\n\n", "")


def test_split_is_deterministic() -> None:
    first = split_conversational_bubbles(LONG_THREE)
    second = split_conversational_bubbles(LONG_THREE)
    third = split_conversational_bubbles(LONG_THREE)
    assert first == second == third


@pytest.mark.parametrize(
    "text",
    [CODE_TEXT, LIST_TEXT, NUMBERED_LIST_TEXT, URL_TEXT, PREFIX_TEXT],
)
def test_structured_or_rich_text_is_never_split(text: str) -> None:
    assert split_conversational_bubbles(text) == [text]


def test_group_long_reply_enqueues_ordered_bubbles_and_keeps_one_history_row(tmp_path: Path) -> None:
    rt = _make_rt(tmp_path, [LLMResponse(content=LONG_THREE)])
    try:
        rt.set_group_enabled("g1@chatroom", True, display_name="测试群")
        res = rt.handle_event(_group_event("bub-1", "在吗"))
        assert res.reply_text == LONG_THREE
        assert 2 <= len(res.outbound_ids) <= 3

        cmds = _drain_outbound(rt)
        assert [c["kind"] for c in cmds] == ["text"] * len(cmds)
        assert [c["text"] for c in cmds] == split_conversational_bubbles(LONG_THREE)
        assert "".join(c["text"] for c in cmds) == LONG_THREE
        assert len(cmds) == len(res.outbound_ids)

        with rt.db.read() as conn:
            turn = conn.execute(
                "SELECT messages_json FROM turns WHERE scope_id = ?",
                ("group:g1@chatroom",),
            ).fetchone()
            assert turn is not None
            messages = json.loads(turn["messages_json"])
            assistant_finals = [
                m for m in messages if m.get("role") == "assistant" and m.get("content") == LONG_THREE
            ]
            assert len(assistant_finals) == 1

            norm = conn.execute(
                "SELECT content, outbound_command_id FROM normalized_messages "
                "WHERE scope_id = ? AND is_bot = 1",
                ("group:g1@chatroom",),
            ).fetchall()
            assert len(norm) == 1
            assert norm[0]["content"] == LONG_THREE
            assert norm[0]["outbound_command_id"] == res.outbound_ids[0]

            grp = conn.execute(
                "SELECT content FROM group_messages WHERE scope_id = ? AND is_bot = 1",
                ("group:g1@chatroom",),
            ).fetchall()
            assert len(grp) == 1
            assert grp[0]["content"] == LONG_THREE
    finally:
        rt.db.close()


@pytest.mark.parametrize(
    "text",
    [CODE_TEXT, LIST_TEXT, NUMBERED_LIST_TEXT, URL_TEXT, PREFIX_TEXT],
)
def test_structured_rich_replies_enqueue_single_bubble(tmp_path: Path, text: str) -> None:
    rt = _make_rt(tmp_path, [LLMResponse(content=text)])
    try:
        rt.set_group_enabled("g1@chatroom", True, display_name="测试群")
        res = rt.handle_event(_group_event(f"skip-{len(text)}", "在吗"))
        assert len(res.outbound_ids) == 1
        cmds = _drain_outbound(rt)
        visible = text.replace("```python\n", "").replace("```\n", "").replace("\n- ", "\n• ")
        assert [c["text"] for c in cmds] == [visible]
        assert res.reply_text == visible
    finally:
        rt.db.close()


def test_wechat_reply_is_identical_in_outbox_quote_and_context(tmp_path: Path) -> None:
    raw = "## **重点**\n- 先试 `demo_id`\n- [链接](https://example.org/a_b)"
    visible = "【重点】\n• 先试 demo_id\n• 链接 https://example.org/a_b"
    rt = _make_rt(tmp_path, [LLMResponse(content=raw)])
    try:
        rt.set_group_enabled("g1@chatroom", True)
        res = rt.handle_event(_group_event("plain", "说说重点"))
        assert res.reply_text == visible
        assert [item["text"] for item in _drain_outbound(rt)] == [visible]
        with rt.db.read() as c:
            assert c.execute("SELECT content FROM normalized_messages WHERE is_bot=1").fetchone()[0] == visible
            assert json.loads(c.execute("SELECT messages_json FROM turns").fetchone()[0])[-1]["content"] == visible
    finally:
        rt.db.close()


def test_short_dm_and_slash_replies_stay_single(tmp_path: Path) -> None:
    # Short group reply
    rt_short = _make_rt(tmp_path / "short", [LLMResponse(content="好的呀！")])
    try:
        rt_short.set_group_enabled("g1@chatroom", True, display_name="测试群")
        res = rt_short.handle_event(_group_event("short-1", "在吗"))
        assert len(res.outbound_ids) == 1
    finally:
        rt_short.db.close()

    # Long DM reply is never split
    rt_dm = _make_rt(tmp_path / "dm", [LLMResponse(content=f"**{LONG_THREE}**")])
    try:
        res = rt_dm.handle_event(
            InboundEvent(
                event_id="dm-1",
                conversation_id="wxid_guest",
                is_group=False,
                sender_id="wxid_guest",
                sender_name="alice",
                text="在吗",
            )
        )
        assert len(res.outbound_ids) == 1
        assert res.reply_text == LONG_THREE
        assert _drain_outbound(rt_dm)[0]["text"] == LONG_THREE
    finally:
        rt_dm.db.close()

    # Slash command output is never split
    rt_cmd = _make_rt(tmp_path / "cmd")
    try:
        rt_cmd.set_group_enabled("g1@chatroom", True, display_name="测试群")
        res = rt_cmd.handle_event(_group_event("cmd-1", "/help"))
        assert len(res.outbound_ids) == 1
    finally:
        rt_cmd.db.close()


def test_reply_with_media_is_not_split(tmp_path: Path) -> None:
    rt = _make_rt(
        tmp_path,
        [
            LLMResponse(
                content="",
                tool_calls=(ToolCall(call_id="st-1", name="send_sticker", arguments={"tag": "开心"}),),
                finish_reason="tool_calls",
            ),
            LLMResponse(content=LONG_THREE),
        ],
        default_persona="klee",
    )
    try:
        stamp = rt.config.stickers_dir / "klee" / "开心.png"
        stamp.parent.mkdir(parents=True, exist_ok=True)
        stamp.write_bytes(b"\x89PNG\r\n\x1a\nfake")
        rt.set_group_enabled("g1@chatroom", True, display_name="测试群")
        res = rt.handle_event(_group_event("media-1", "发个开心表情"))
        assert res.reply_text == LONG_THREE
        assert len(res.outbound_ids) == 2

        with rt.db.read() as conn:
            rows = conn.execute(
                "SELECT kind, text FROM outbound_commands WHERE conversation_id = ? ORDER BY rowid ASC",
                ("g1@chatroom",),
            ).fetchall()
        assert [r["kind"] for r in rows] == ["text", "image"]
        assert rows[0]["text"] == LONG_THREE
    finally:
        rt.db.close()


def test_lease_returns_rows_in_insertion_order_for_identical_timestamps(tmp_path: Path) -> None:
    rt = _make_rt(tmp_path)
    try:
        now = 1_700_000_000.0
        with rt.db.transaction() as conn:
            for idx, text in enumerate(("first", "second", "third")):
                conn.execute(
                    """
                    INSERT INTO outbound_commands
                        (command_id, conversation_id, kind, text, media_url, media_file,
                         status, attempts, lease_until, created_at, updated_at)
                    VALUES (?, ?, 'text', ?, '', '', 'pending', 0, 0, ?, ?)
                    """,
                    (f"cmd-{idx}", "g1@chatroom", text, now, now),
                )
        cmds = _drain_outbound(rt)
        assert [c["text"] for c in cmds] == ["first", "second", "third"]
    finally:
        rt.db.close()
