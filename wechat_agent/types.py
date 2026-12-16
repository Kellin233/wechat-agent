"""Core immutable domain types for wechat-agent.

Key architectural invariant:
- `Scope` defines where data lives and where replies go (DM vs a specific group).
- `Actor` defines who triggered the current turn and their authority.
They are constructed ONCE at the runtime boundary from verified platform IDs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

ScopeType = Literal["dm", "group"]
ActorKind = Literal["user", "system"]
MemoryCategory = Literal["private", "member_trait", "group_culture", "persona_note", "episodic"]


@dataclass(frozen=True)
class Scope:
    """Conversation boundary. All memory/history SQL is strictly scoped to `scope_id`."""

    scope_type: ScopeType
    scope_id: str          # "dm:<wxid>" or "group:<chatroom_id>"
    conversation_id: str   # Raw platform conversation ID (unique reply target)
    context_version: int = 1
    display_name: str = ""

    @staticmethod
    def make_id(scope_type: ScopeType, conversation_id: str) -> str:
        return f"{scope_type}:{conversation_id}"


@dataclass(frozen=True)
class Actor:
    """Principal who triggered the current turn. System tasks never inherit admin."""

    kind: ActorKind
    user_id: str           # Stable wxid, or "system"
    display_name: str      # Display only; never used for authorization
    is_admin: bool = False
    # Scoped capabilities explicitly granted by super-admin in the current group only.
    # Never includes delegation rights (only `is_admin` may grant/revoke permissions).
    capabilities: frozenset[str] = field(default_factory=frozenset)

    def has_capability(self, cap: str) -> bool:
        if self.is_admin:
            return True
        if not cap:
            return True
        if "group_mod" in self.capabilities and cap in {
            "manage_quotes",
            "manage_memory",
            "repeat_reminder",
            "no_cooldown",
        }:
            return True
        return cap in self.capabilities


@dataclass(frozen=True)
class MediaAttachment:
    """Reference to an inbound image/sticker. Base64 is never persisted into turns."""

    kind: Literal["image", "sticker"]
    mime: str = "image/jpeg"
    local_path: str = ""
    caption: str = ""
    media_id: str = ""


@dataclass(frozen=True)
class InboundEvent:
    """Normalized platform-agnostic inbound event (supports both legacy text and raw envelopes)."""

    event_id: str
    conversation_id: str
    is_group: bool
    sender_id: str
    sender_name: str
    text: str
    mentioned: bool = False
    group_name: str = ""
    media: tuple[MediaAttachment, ...] = ()
    timestamp: float = 0.0
    # Optional explicitly resolved mentioned member IDs (only populated when uniquely known)
    mentioned_user_ids: tuple[str, ...] = ()
    # Optional known aliases for sender (WeChat remark / room nickname / original nick)
    sender_aliases: tuple[str, ...] = ()
    # Raw envelope fields (Bronze -> Silver pipeline; all optional for backward compatibility)
    server_msg_id: str = ""
    source_time: float = 0.0
    ingest_mode: Literal["live", "backfill"] = "live"
    raw_msg_type: str = ""
    raw_payload: str = ""
    account_id: str = ""
    # Optional per-group bot nickname reported directly by the platform adapter
    bot_group_nick: str = ""
    voice_b64: str = field(default="", repr=False)
    voice_reference: str = ""


@dataclass(frozen=True)
class ToolCall:
    call_id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class LLMResponse:
    content: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    finish_reason: str = "stop"
    input_tokens: int = 0
    output_tokens: int = 0
    raw_model: str = ""


@dataclass(frozen=True)
class OutboundItem:
    kind: Literal["text", "image", "file", "video", "voice", "image_batch", "forward_bundle"] = "text"
    text: str = ""
    media_url: str = ""
    media_file: str = ""


@dataclass(frozen=True)
class ToolResult:
    ok: bool
    data: dict[str, Any] = field(default_factory=dict)
    # Human-readable formatted reply for `side_channel` command execution
    display_text: str = ""
    # Concise text/JSON summary returned to LLM when called inside AgentLoop
    llm_summary: str = ""
    outbound_media: tuple[OutboundItem, ...] = ()
    error: str = ""


@dataclass(frozen=True)
class MemoryItem:
    id: int
    scope_id: str
    subject_id: str
    category: MemoryCategory
    content: str
    importance: int = 2
    pinned: bool = False
    source_event_id: str | None = None
    created_at: float = 0.0
    updated_at: float = 0.0


@dataclass(frozen=True)
class StoredTurn:
    """One atomic conversation turn (user input + any tool call/result pairs + final assistant)."""

    turn_id: str
    scope_id: str
    context_version: int
    actor_id: str
    actor_name: str
    messages: tuple[dict[str, Any], ...]
    created_at: float
