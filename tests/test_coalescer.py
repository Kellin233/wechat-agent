"""Unit tests for the standalone `TurnCoalescer` module."""

from __future__ import annotations

import threading
import time

from wechat_agent.core.coalescer import (
    TurnCoalescer,
    is_same_group_prompt,
    merge_burst_texts,
    normalize_dedup_text,
    stronger_planner_trigger,
)


def test_coalescer_empty_mention_folds_followup_cleanly() -> None:
    c = TurnCoalescer()
    result_holder: list[object] = []

    def leader() -> None:
        res = c.coalesce_empty_mention(
            scope_id="group:g1@chatroom",
            sender_id="u1",
            plan_window_fn=lambda f, l: (0.12, 0.5),
        )
        result_holder.append(res)

    t = threading.Thread(target=leader)
    t.start()
    # Wait briefly until leader registers its empty-mention slot
    deadline = time.monotonic() + 1.0
    while ("group:g1@chatroom", "u1") not in c.empty_mention_buffers and time.monotonic() < deadline:
        time.sleep(0.005)

    folded = c.try_fold_into_empty_mention(
        scope_id="group:g1@chatroom",
        sender_id="u1",
        text="帮我查下明天的天气",
        media=(),
    )
    assert folded is True
    t.join(timeout=2.0)
    assert len(result_holder) == 1
    res = result_holder[0]
    assert res.is_leader is True
    assert res.empty_no_content is False
    assert res.merged_text == "帮我查下明天的天气"
    assert res.allow_semantic_skip is False
    assert res.planner_trigger is None


def test_coalescer_prompt_and_output_dedup_windows() -> None:
    c = TurnCoalescer(output_dedup_window_s=30.0, group_prompt_dedup_window_s=15.0)
    scope = "group:g1@chatroom"

    # Cross-speaker prompt dedup: u1 claims, u2 is deduped, release frees it for u2
    assert c.claim_or_dedup_group_prompt(scope, "u1", "今天北京天气怎么样？") is False
    assert c.claim_or_dedup_group_prompt(scope, "u2", "今天北京天气怎么样") is True
    c.release_group_prompt(scope, "u1", "今天北京天气怎么样？")
    assert c.claim_or_dedup_group_prompt(scope, "u2", "今天北京天气怎么样") is False

    # Output dedup catches exact & near-identical strings
    assert c.is_duplicate_outbound(scope, "可莉今天去蒙德河边炸鱼啦，收获满满！") is False
    c.record_outbound_text(scope, "可莉今天去蒙德河边炸鱼啦，收获满满！")
    assert c.is_duplicate_outbound(scope, "可莉今天去蒙德河边炸鱼啦，收获满满") is True
    assert c.is_duplicate_outbound(scope, "完全不相关的另一段新回复内容") is False


def test_coalescer_helpers() -> None:
    assert normalize_dedup_text("你好，世界！") == "你好世界"
    assert is_same_group_prompt(normalize_dedup_text("今天吃什么好呢"), normalize_dedup_text("今天吃什么好呢！"))
    assert merge_burst_texts(["第一句", "第一句", "第二句"]) == "第一句\n第二句"
    assert stronger_planner_trigger("ambient_bubble", "alias_hit") == "alias_hit"
    assert stronger_planner_trigger("active_dialog", None) is None


def test_inflight_same_intent_followup_is_conservative() -> None:
    from wechat_agent.core.coalescer import is_same_intent_followup

    assert is_same_intent_followup("总结一下", "总结呢")
    assert is_same_intent_followup("帮我总结一下今天的聊天", "总结呢")
    assert is_same_intent_followup("总结一下", "总结一下")
    assert is_same_intent_followup("总结一下", "总结吧")

    # Near-similar but genuinely different requests must not be merged.
    assert not is_same_intent_followup("帮我分析一下这个项目的风险", "风险")
    assert not is_same_intent_followup("帮我分析一下这个项目的风险", "项目")
    assert not is_same_intent_followup("帮我查一下订单", "订单呢")
    assert not is_same_intent_followup("总结一下今天的聊天", "总结一下明天的聊天")
    assert not is_same_intent_followup("总结一下今天的重点", "总结明天的重点呢")
    assert not is_same_intent_followup("总结一下", "帮我查一下明天的天气")

    # Acknowledgements / thanks / presence checks are not duplicate generation requests.
    for reply in ("好的", "好", "谢谢", "感谢", "嗯", "恩", "哦", "在吗", "人呢", "收到"):
        assert not is_same_intent_followup("总结一下", reply)

    c = TurnCoalescer()
    token = c.begin_inflight_turn(
        scope_id="group:synth-group-22",
        sender_id="u_synth_22_a",
        text="总结一下",
    )
    assert c.is_same_intent_inflight_followup(
        scope_id="group:synth-group-22",
        sender_id="u_synth_22_a",
        text="总结呢",
    )
    assert not c.is_same_intent_inflight_followup(
        scope_id="group:synth-group-22",
        sender_id="u_synth_22_b",
        text="总结呢",
    )
    assert not c.is_same_intent_inflight_followup(
        scope_id="group:other-synth-22",
        sender_id="u_synth_22_a",
        text="总结呢",
    )
    assert not c.is_same_intent_inflight_followup(
        scope_id="group:synth-group-22",
        sender_id="u_synth_22_a",
        text="帮我查一下明天的天气",
    )
    c.finish_inflight_turn(token)
    assert not c.is_same_intent_inflight_followup(
        scope_id="group:synth-group-22",
        sender_id="u_synth_22_a",
        text="总结呢",
    )


def test_inflight_turn_timeout_and_waiter_outcome_semantics() -> None:
    c = TurnCoalescer()
    scope = "group:synth-group-22"
    turn = c.begin_inflight_turn(
        scope_id=scope,
        sender_id="u_synth_22_a",
        text="总结一下",
    )
    assert c.match_inflight_followup(
        scope_id=scope,
        sender_id="u_synth_22_a",
        text="总结呢",
    ) is turn
    c.register_inflight_waiter(turn, "task-waiter")
    c.finish_inflight_turn(turn, reply_committed=False)
    assert c.wait_for_inflight_outcome(turn, timeout_s=0.0) is False

    # Only an actually committed reply suppresses the waiter.
    turn2 = c.begin_inflight_turn(
        scope_id=scope,
        sender_id="u_synth_22_a",
        text="总结一下",
    )
    c.register_inflight_waiter(turn2, "task-waiter-2")
    c.finish_inflight_turn(turn2, reply_committed=True)
    assert c.wait_for_inflight_outcome(turn2, timeout_s=0.0) is True

    # Stale records expire via started_at even if finish was never called.
    stale = c.begin_inflight_turn(
        scope_id=scope,
        sender_id="u_synth_22_a",
        text="总结一下",
    )
    stale.started_at -= c.inflight_turn_ttl_s + 1.0
    assert not c.is_same_intent_inflight_followup(
        scope_id=scope,
        sender_id="u_synth_22_a",
        text="总结呢",
    )
    assert c.match_inflight_followup(
        scope_id=scope,
        sender_id="u_synth_22_a",
        text="总结呢",
    ) is None
    assert c._inflight_turns == {}
