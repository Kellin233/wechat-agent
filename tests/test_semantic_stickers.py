"""Offline contract tests for semantic sticker indexing, per-scope anti-repeat, and sticker_only dispatch."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Sequence

from wechat_agent.config import AgentConfig
from wechat_agent.core.session import SessionRuntime
from wechat_agent.core.tools import ToolContext, ToolRegistry
from wechat_agent.memory.service import ScopedMemory
from wechat_agent.storage.db import Database
from wechat_agent.tools.all import register_all_tools
from wechat_agent.tools.stickers import (
    _h_delete_sticker,
    _h_send_sticker,
    index_sticker,
    pick_sticker_semantic,
    record_sticker_usage,
    sticker_id_for,
)
from wechat_agent.types import Actor, InboundEvent, LLMResponse, MediaAttachment, Scope

PNG = b"\x89PNG\r\n\x1a\nfake"


class _SeqProvider:
    def __init__(self, responses: Sequence[LLMResponse] = ()) -> None:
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
        self.calls.append({"instructions": instructions, "messages": list(messages), "tools": list(tools)})
        if self._responses:
            return self._responses.pop(0)
        return LLMResponse(content="ok")


def _make_sticker(root: Path, pack: str, name: str) -> Path:
    p = root / pack / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(PNG)
    return p


def _make_runtime(
    tmp_path: Path,
    *,
    reply_responses: Sequence[LLMResponse] = (),
    planner_responses: Sequence[LLMResponse] = (),
    proactive_cooldown_s: float = 150.0,
    ambient_probe_every_n: int = 12,
) -> tuple[SessionRuntime, _SeqProvider, _SeqProvider]:
    from wechat_agent.tools.all import register_all_tools as _register

    pdir = tmp_path / "personas"
    pdir.mkdir(parents=True, exist_ok=True)
    (pdir / "assistant.md").write_text(
        "---\nname: 小助手\naliases: [助手]\n---\n你是测试助手。", encoding="utf-8"
    )
    cfg = AgentConfig(
        data_dir=tmp_path / "data",
        personas_dir=pdir,
        default_persona="assistant",
        admin_user_id="wxid_admin",
        group_cooldown_s=0.0,
        group_hourly_cap=0,
        output_dedup_window_s=0.0,
        group_prompt_dedup_window_s=0.0,
        proactive_cooldown_s=proactive_cooldown_s,
        ambient_probe_every_n=ambient_probe_every_n,
    )
    db = Database(cfg.db_path)
    reply_prov = _SeqProvider(reply_responses)
    planner_prov = _SeqProvider(planner_responses)
    reg = ToolRegistry()
    _register(reg, config=cfg)
    rt = SessionRuntime(
        config=cfg,
        db=db,
        provider=reply_prov,
        planner_provider=planner_prov,
        registry=reg,
    )
    rt.sync_heartbeat(startup=False, self_nick="测试助手")
    return rt, reply_prov, planner_prov


def test_sticker_schema_is_created_idempotently_and_preserves_rows(tmp_path: Path) -> None:
    db_path = tmp_path / "agent.db"
    # Simulate an older database that predates the sticker tables.
    import sqlite3

    legacy = sqlite3.connect(db_path)
    legacy.execute("CREATE TABLE legacy_marker (value TEXT NOT NULL)")
    legacy.execute("INSERT INTO legacy_marker (value) VALUES ('keep-me')")
    legacy.commit()
    legacy.close()

    db = Database(db_path)
    with db.read() as conn:
        tables = {str(r[0]) for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        assert conn.execute("SELECT value FROM legacy_marker").fetchone()[0] == "keep-me"
    assert {"sticker_index", "sticker_usage"} <= tables
    with db.transaction() as conn:
        conn.execute(
            "INSERT INTO sticker_index (sticker_id, pack, rel_path, emotion_tags, caption, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            ("sid1", "klee", "klee/开心.png", '["开心"]', "", 1.0),
        )
        conn.execute(
            "INSERT INTO sticker_usage (sticker_id, scope_id, usage_count, last_used_at) VALUES (?, ?, ?, ?)",
            ("sid1", "group:g1@chatroom", 2, 5.0),
        )
    db.close()

    db2 = Database(db_path)
    with db2.read() as conn:
        assert conn.execute("SELECT COUNT(*) FROM sticker_index").fetchone()[0] == 1
        row = conn.execute("SELECT * FROM sticker_usage").fetchone()
    assert row["usage_count"] == 2 and row["last_used_at"] == 5.0
    db2.close()


def test_index_sticker_defaults_and_fake_captioner(tmp_path: Path) -> None:
    root = tmp_path / "stickers"
    happy = _make_sticker(root, "klee", "开心.png")
    sad = _make_sticker(root, "klee", "难过_2.png")
    db = Database(tmp_path / "agent.db")

    sid = index_sticker(db, root, pack="klee", path=happy)
    assert sid == sticker_id_for("klee", "开心.png")

    captured: list[Path] = []

    def fake_captioner(path: Path) -> tuple[list[str], str]:
        captured.append(path)
        return ["难过", "sad"], "垂头丧气"

    sid_sad = index_sticker(db, root, pack="klee", path=sad, captioner=fake_captioner)
    assert captured == [sad]
    with db.read() as conn:
        row = conn.execute("SELECT * FROM sticker_index WHERE sticker_id = ?", (sid_sad,)).fetchone()
    tags = json.loads(row["emotion_tags"])
    assert "难过" in tags and "sad" in tags
    assert row["caption"] == "垂头丧气"

    # Invalid/unknown path never indexes (whitelist/path-traversal guard)
    outside = tmp_path / "evil.png"
    outside.write_bytes(PNG)
    assert index_sticker(db, root, pack="klee", path=outside) is None
    assert index_sticker(db, root, pack="..", path=happy) is None
    assert index_sticker(db, root, pack="../klee", path=happy) is None
    with db.read() as conn:
        assert conn.execute("SELECT COUNT(*) FROM sticker_index").fetchone()[0] == 2

    # A deleted/renamed asset leaves a stale index row behind; it is ignored without error.
    happy.unlink()
    assert pick_sticker_semantic(db, root, "klee", "group:g1", "开心", now=1000.0) is None
    db.close()


def test_captioner_failure_falls_back_to_filename_tags(tmp_path: Path) -> None:
    root = tmp_path / "stickers"
    p = _make_sticker(root, "klee", "鼓掌.png")
    db = Database(tmp_path / "agent.db")

    def broken(_path: Path) -> tuple[list[str], str]:
        raise RuntimeError("vision backend offline")

    sid = index_sticker(db, root, pack="klee", path=p, captioner=broken)
    assert sid
    with db.read() as conn:
        row = conn.execute("SELECT * FROM sticker_index WHERE sticker_id = ?", (sid,)).fetchone()
    assert "鼓掌" in json.loads(row["emotion_tags"])
    assert row["caption"] == ""
    db.close()


def test_semantic_pick_exact_substring_caption_and_no_match(tmp_path: Path) -> None:
    root = tmp_path / "stickers"
    _make_sticker(root, "klee", "开心.png")
    sad = _make_sticker(root, "klee", "难过.png")
    _make_sticker(root, "common", "鼓掌.gif")
    db = Database(tmp_path / "agent.db")
    index_sticker(db, root, pack="klee", path=sad, captioner=lambda p: (["低落"], "垂头丧气"))

    exact = pick_sticker_semantic(db, root, "klee", "group:g1@chatroom", "开心", now=1000.0)
    assert exact is not None and exact[1].name == "开心.png"

    substring = pick_sticker_semantic(db, root, "klee", "group:g1@chatroom", "难", now=1000.0)
    assert substring is not None and substring[1].name == "难过.png"

    caption = pick_sticker_semantic(db, root, "klee", "group:g1@chatroom", "垂头丧气", now=1000.0)
    assert caption is not None and caption[1].name == "难过.png"

    assert pick_sticker_semantic(db, root, "klee", "group:g1@chatroom", "量子力学", now=1000.0) is None

    # Deterministic: repeated identical calls select the same sticker.
    assert pick_sticker_semantic(db, root, "klee", "group:g1", "鼓掌", now=1000.0) == pick_sticker_semantic(
        db, root, "klee", "group:g1", "鼓掌", now=1000.0
    )
    db.close()


def test_anti_repeat_window_is_per_scope(tmp_path: Path) -> None:
    root = tmp_path / "stickers"
    p = _make_sticker(root, "klee", "开心.png")
    db = Database(tmp_path / "agent.db")
    sid = index_sticker(db, root, pack="klee", path=p)
    assert sid

    now = 10_000.0
    first = pick_sticker_semantic(db, root, "klee", "group:gA@chatroom", "开心", now=now)
    assert first is not None
    record_sticker_usage(db, sid, "group:gA@chatroom", now=now)

    # Same scope inside 30 minutes -> filtered.
    assert pick_sticker_semantic(db, root, "klee", "group:gA@chatroom", "开心", now=now + 60) is None
    # Different scope is unaffected.
    assert pick_sticker_semantic(db, root, "klee", "group:gB@chatroom", "开心", now=now + 60) is not None
    # After the window expires it becomes available again.
    assert pick_sticker_semantic(db, root, "klee", "group:gA@chatroom", "开心", now=now + 1801) is not None
    db.close()


def _tool_ctx(db: Database, cfg: AgentConfig, scope: Scope) -> ToolContext:
    return ToolContext(
        scope=scope,
        actor=Actor("user", "u1", "Alice"),
        memory=ScopedMemory(db, scope),
        db=db,
        registry=ToolRegistry(),
        source="llm",
        config=cfg,
    )


def test_send_sticker_rejects_recent_and_isolates_scopes(tmp_path: Path) -> None:
    cfg = AgentConfig(data_dir=tmp_path / "data", default_persona="klee")
    _make_sticker(cfg.stickers_dir, "klee", "开心.png")
    db = Database(cfg.db_path)

    scope_a = Scope("group", "group:gA@chatroom", "gA@chatroom")
    scope_b = Scope("group", "group:gB@chatroom", "gB@chatroom")
    first = _h_send_sticker(_tool_ctx(db, cfg, scope_a), {"tag": "开心"})
    assert first.ok and len(first.outbound_media) == 1
    assert first.outbound_media[0].media_url == "/wechat/agent/stickers/klee/开心.png"

    second = _h_send_sticker(_tool_ctx(db, cfg, scope_a), {"tag": "开心"})
    assert not second.ok and second.error == "sticker_recently_sent"
    assert second.outbound_media == ()

    other = _h_send_sticker(_tool_ctx(db, cfg, scope_b), {"tag": "开心"})
    assert other.ok and len(other.outbound_media) == 1

    with db.read() as conn:
        assert conn.execute("SELECT COUNT(*) FROM sticker_index").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM sticker_usage").fetchone()[0] == 2
    db.close()


def test_group_repeater_sticker_only_dispatches_single_image(tmp_path: Path) -> None:
    rt, reply_prov, planner_prov = _make_runtime(
        tmp_path,
        planner_responses=[
            LLMResponse(content='{"action":"sticker_only","reason":"接梗","mood":"无语"}')
        ],
    )
    _make_sticker(rt.config.stickers_dir, "assistant", "无语.png")
    rt.set_group_enabled("g1@chatroom", True, display_name="测试群")
    rt.handle_event(InboundEvent("ch-on", "g1@chatroom", True, "wxid_admin", "admin", "/插话 on", True))

    rt.handle_event(InboundEvent("rp1", "g1@chatroom", True, "u1", "Alice", "一样的话", False))
    rt.handle_event(InboundEvent("rp2", "g1@chatroom", True, "u2", "Bob", "一样的话", False))
    res = rt.handle_event(InboundEvent("rp3", "g1@chatroom", True, "u3", "Carol", "一样的话", False))

    assert res.reason == "sticker_only"
    assert len(res.outbound_ids) == 1
    assert len(planner_prov.calls) == 1
    assert reply_prov.calls == []  # Right-Brain AgentLoop never runs

    with rt.db.read() as conn:
        out = conn.execute(
            "SELECT kind, media_url FROM outbound_commands WHERE kind = 'image'"
        ).fetchall()
        assert [str(r["kind"]) for r in out] == ["image"]
        assert out[0]["media_url"] == "/wechat/agent/stickers/assistant/无语.png"
        silver = conn.execute(
            "SELECT msg_type, content, media_summary FROM normalized_messages WHERE is_bot = 1 AND msg_type = 'image'"
        ).fetchall()
        assert len(silver) == 1
        assert silver[0]["content"] == ""
        assert "无语" in str(silver[0]["media_summary"])
        tasks = conn.execute("SELECT status FROM inbox_tasks WHERE event_id = 'rp3'").fetchone()
        assert tasks["status"] == "done"
        usage = conn.execute(
            "SELECT usage_count FROM sticker_usage WHERE scope_id = 'group:g1@chatroom'"
        ).fetchall()
        assert len(usage) == 1 and usage[0]["usage_count"] == 1
        # No fabricated assistant turn: sticker_only is delivered straight to outbound.
        assert conn.execute("SELECT COUNT(*) FROM turns").fetchone()[0] == 0

    assert rt._last_proactive_reply_at.get("group:g1@chatroom", 0.0) > 0.0
    assert rt._ambient_since_probe.get("group:g1@chatroom") == 0
    rt.db.close()


def test_sticker_only_no_match_is_silent_and_disallowed_falls_back_to_text(tmp_path: Path) -> None:
    # No matching sticker for the planner's mood.
    rt, reply_prov, planner_prov = _make_runtime(
        tmp_path / "nomatch",
        planner_responses=[
            LLMResponse(content='{"action":"sticker_only","reason":"接梗","mood":"量子力学"}')
        ],
    )
    _make_sticker(rt.config.stickers_dir, "assistant", "无语.png")
    rt.set_group_enabled("g2@chatroom", True, display_name="测试群")
    rt.handle_event(InboundEvent("n-on", "g2@chatroom", True, "wxid_admin", "admin", "/插话 on", True))
    rt.handle_event(InboundEvent("np1", "g2@chatroom", True, "u1", "Alice", "同句", False))
    rt.handle_event(InboundEvent("np2", "g2@chatroom", True, "u2", "Bob", "同句", False))
    res = rt.handle_event(InboundEvent("np3", "g2@chatroom", True, "u3", "Carol", "同句", False))

    assert res.reason == "sticker_only_no_match"
    assert res.outbound_ids == ()
    assert reply_prov.calls == []
    with rt.db.read() as conn:
        assert conn.execute("SELECT COUNT(*) FROM outbound_commands WHERE kind = 'image'").fetchone()[0] == 0
        assert conn.execute("SELECT status FROM inbox_tasks WHERE event_id = 'np3'").fetchone()[0] == "done"
        assert conn.execute("SELECT COUNT(*) FROM sticker_usage").fetchone()[0] == 0
    rt.db.close()

    # sticker_only is forbidden for alias_hit, even when a sticker matches.
    rt2, reply_prov2, planner_prov2 = _make_runtime(
        tmp_path / "disallowed",
        planner_responses=[
            LLMResponse(content='{"action":"sticker_only","reason":"卖萌","mood":"无语"}')
        ],
    )
    _make_sticker(rt2.config.stickers_dir, "assistant", "无语.png")
    rt2.set_group_enabled("g3@chatroom", True, display_name="测试群")
    res2 = rt2.handle_event(
        InboundEvent("al1", "g3@chatroom", True, "u1", "Alice", "测试助手你怎么看", False)
    )
    # alias_hit may not use sticker_only; it must degrade to a normal text reply.
    assert res2.reason == "agent_replied"
    assert len(res2.outbound_ids) == 1
    assert len(planner_prov2.calls) == 1
    assert len(reply_prov2.calls) == 1
    with rt2.db.read() as conn:
        kinds = [
            str(r["kind"])
            for r in conn.execute("SELECT kind FROM outbound_commands ORDER BY rowid").fetchall()
        ]
        assert kinds == ["text"]
        assert conn.execute("SELECT status FROM inbox_tasks WHERE event_id = 'al1'").fetchone()[0] == "done"
    rt2.db.close()


def test_sticker_only_rate_limited_marks_dropped_without_outbound(tmp_path: Path) -> None:
    rt, reply_prov, _planner_prov = _make_runtime(
        tmp_path,
        planner_responses=[
            LLMResponse(content='{"action":"sticker_only","reason":"接梗","mood":"无语"}')
        ],
    )
    _make_sticker(rt.config.stickers_dir, "assistant", "无语.png")
    rt.set_group_enabled("g4@chatroom", True, display_name="测试群")
    rt.handle_event(InboundEvent("rl-on", "g4@chatroom", True, "wxid_admin", "admin", "/插话 on", True))
    rt.handle_event(InboundEvent("rl1", "g4@chatroom", True, "u1", "Alice", "同句", False))
    rt.handle_event(InboundEvent("rl2", "g4@chatroom", True, "u2", "Bob", "同句", False))

    # Initial read-only precheck passes, but the deferred consume check rejects.
    def _fake_rate_limit(scope_id: str, actor: Actor, *, consume: bool = True) -> tuple[bool, str]:
        return (True, "") if not consume else (False, "cooldown")

    rt._check_group_rate_limit = _fake_rate_limit  # type: ignore[assignment]
    res = rt.handle_event(InboundEvent("rl3", "g4@chatroom", True, "u3", "Carol", "同句", False))

    assert res.rate_limited and res.reason == "cooldown"
    assert res.outbound_ids == ()
    assert reply_prov.calls == []
    with rt.db.read() as conn:
        assert conn.execute("SELECT COUNT(*) FROM outbound_commands WHERE kind = 'image'").fetchone()[0] == 0
        assert conn.execute("SELECT status FROM inbox_tasks WHERE event_id = 'rl3'").fetchone()[0] == "dropped"
        assert conn.execute("SELECT COUNT(*) FROM sticker_usage").fetchone()[0] == 0
    rt.db.close()


def test_ambient_bubble_sticker_only_dispatch_and_recent_silent_skip(tmp_path: Path) -> None:
    rt, reply_prov, planner_prov = _make_runtime(
        tmp_path,
        planner_responses=[
            LLMResponse(content='{"action":"sticker_only","reason":"冒泡","mood":"鼓掌"}'),
            LLMResponse(content='{"action":"sticker_only","reason":"冒泡","mood":"鼓掌"}'),
        ],
        proactive_cooldown_s=0.0,
        ambient_probe_every_n=1,
    )
    _make_sticker(rt.config.stickers_dir, "assistant", "鼓掌.png")
    rt.set_group_enabled("g5@chatroom", True, display_name="测试群")
    rt.handle_event(InboundEvent("am-on", "g5@chatroom", True, "wxid_admin", "admin", "/冒泡 on", True))

    first = rt.handle_event(InboundEvent("am1", "g5@chatroom", True, "u1", "Alice", "今天真不错", False))
    assert first.reason == "sticker_only"
    assert len(first.outbound_ids) == 1
    assert reply_prov.calls == []
    with rt.db.read() as conn:
        assert conn.execute("SELECT COUNT(*) FROM outbound_commands WHERE kind = 'image'").fetchone()[0] == 1

    # A second ambient probe within the 30-minute window has no eligible candidate -> silent skip.
    second = rt.handle_event(InboundEvent("am2", "g5@chatroom", True, "u2", "Bob", "确实不错", False))
    assert second.reason == "sticker_only_no_match"
    assert second.ambient_only
    assert second.outbound_ids == ()
    assert len(planner_prov.calls) == 2
    assert reply_prov.calls == []
    with rt.db.read() as conn:
        assert conn.execute("SELECT COUNT(*) FROM outbound_commands WHERE kind = 'image'").fetchone()[0] == 1
        assert conn.execute("SELECT status FROM inbox_tasks WHERE event_id = 'am2'").fetchone()[0] == "done"
        assert conn.execute("SELECT COUNT(*) FROM turns").fetchone()[0] == 0
    rt.db.close()


def test_saved_sticker_uses_provider_captioner(tmp_path: Path) -> None:
    rt, reply_prov, _planner_prov = _make_runtime(
        tmp_path,
        reply_responses=[
            LLMResponse(content='{"tags":["开心","庆祝"],"caption":"笑脸比耶"}'),
        ],
    )
    rt.handle_event(
        InboundEvent("cap-arm", "wxid_admin", False, "wxid_admin", "admin", "/存表情 开心")
    )
    upload = tmp_path / "upload.png"
    upload.write_bytes(PNG)
    saved = rt.handle_event(
        InboundEvent(
            "cap-up",
            "wxid_admin",
            False,
            "wxid_admin",
            "admin",
            "",
            media=(MediaAttachment(kind="image", mime="image/png", local_path=str(upload)),),
        )
    )
    assert saved.reason == "sticker_saved"
    assert len(reply_prov.calls) == 1  # one offline vision-caption call
    with rt.db.read() as conn:
        row = conn.execute(
            "SELECT emotion_tags, caption FROM sticker_index WHERE rel_path LIKE 'assistant/开心%'"
        ).fetchone()
    assert row is not None
    assert "开心" in json.loads(row["emotion_tags"]) and "庆祝" in json.loads(row["emotion_tags"])
    assert row["caption"] == "笑脸比耶"
    rt.db.close()


def test_delete_sticker_clears_index_and_usage_so_reupload_is_usable(tmp_path: Path) -> None:
    cfg = AgentConfig(data_dir=tmp_path / "data", default_persona="klee")
    stamp = _make_sticker(cfg.stickers_dir, "klee", "开心.png")
    db = Database(cfg.db_path)
    scope = Scope("group", "group:gD@chatroom", "gD@chatroom")

    first = _h_send_sticker(_tool_ctx(db, cfg, scope), {"tag": "开心"})
    assert first.ok
    ctx = _tool_ctx(db, cfg, scope)
    ctx.raw_args = "开心"
    deleted = _h_delete_sticker(ctx, {})
    assert deleted.ok and not stamp.exists()
    with db.read() as conn:
        assert conn.execute("SELECT COUNT(*) FROM sticker_index").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM sticker_usage").fetchone()[0] == 0

    # Re-uploading the same filename must not inherit the old last_used_at.
    stamp.write_bytes(PNG)
    again = _h_send_sticker(_tool_ctx(db, cfg, scope), {"tag": "开心"})
    assert again.ok and len(again.outbound_media) == 1
    db.close()
