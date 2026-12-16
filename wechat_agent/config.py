"""Configuration loading for wechat-agent."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_VIDEO_SEND_MAX_MB = 24


def _load_dotenv(env_path: Path) -> None:
    if not env_path.is_file():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


@dataclass(frozen=True)
class AgentConfig:
    provider: str = "codex"  # "codex" | "openai_compat"
    codex_auth_path: Path = Path.home() / ".codex" / "auth.json"
    codex_model: str = "gpt-5.3-codex"
    codex_reasoning_effort: str = "low"
    codex_url: str = "https://chatgpt.com/backend-api/codex/responses"

    openai_base_url: str = "https://api.openai.com/v1"
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"

    host: str = "127.0.0.1"
    port: int = 8787
    agent_token: str = ""
    admin_user_id: str = ""
    budget_daily: str = "5"
    budget_monthly: str = "50"
    group_budgets: str = "{}"
    budget_holidays: str = ""

    data_dir: Path = Path("./data")
    personas_dir: Path = Path("./personas")
    skills_dir: Path = Path("./skills")
    default_persona: str = "assistant"

    max_model_turns: int = 4
    max_tool_calls: int = 6
    turn_timeout_s: float = 45.0
    history_max_turns: int = 12
    history_max_chars: int = 12000

    group_cooldown_s: float = 6.0
    group_hourly_cap: int = 40
    command_lease_s: float = 25.0
    burst_quiet_s: float = 0.0
    burst_max_wait_s: float = 4.0
    empty_mention_quiet_s: float = 2.5
    stale_event_s: float = 0.0
    output_dedup_window_s: float = 45.0
    group_prompt_dedup_window_s: float = 15.0
    planner_model: str = ""
    in_dialog_window_s: float = 45.0
    proactive_cooldown_s: float = 150.0
    repeater_min_senders: int = 3
    ambient_probe_every_n: int = 12
    media_max_bytes: int = 500 * 1024 * 1024
    media_max_age_s: float = 7 * 86400.0
    auto_image_caption: bool = False
    diagnosis_interval_s: float = 21600.0
    diagnosis_first_lookback_messages: int = 200
    diagnosis_scan_max_messages: int = 400
    diagnosis_max_turns_per_scope: int = 20
    double_reply_window_s: float = 10.0
    consolidation_interval_s: float = 21600.0
    consolidation_max_groups: int = 5
    sandbox_bay_url: str = ""
    sandbox_bay_token: str = ""
    sandbox_profile: str = "python-default"
    sandbox_ttl_s: int = 900
    sandbox_timeout_s: int = 20

    # Layer-0 Heartflow. Appended last so positional construction of all
    # pre-existing fields stays backward compatible. Dataclass default stays
    # `legacy`; only `from_env()` defaults to `soft`.
    heartflow_mode: str = "legacy"
    heartflow_talk_value: float = 0.85
    heartflow_view_floor: float = 0.20
    heartflow_silence_wake: bool = False

    # Outbound media delivery options (all parameter-driven, no hardcoded chat names).
    image_batch_enabled: bool = True
    link_merge_forward: bool = False
    link_merge_forward_staging_chat: str = ""
    max_video_mb: int = 100
    video_target_mb: int = 14
    video_send_max_mb: int = DEFAULT_VIDEO_SEND_MAX_MB
    video_max_duration_s: int = 480
    bilibili_video_max_duration_s: int = 300
    auto_url_async: bool = False
    url_cache_ttl_s: float = 3600.0
    auto_url_dedup_window_s: float = 1800.0
    dashscope_api_key: str = field(default="", repr=False)
    voice_input: bool = True
    voice_output: bool = True
    voice_group_all: bool = False
    voice_max_duration: int = 30
    voice_id: str = "longanyang"
    voice_profiles: dict = field(default_factory=dict, compare=False)
    voice_chances: tuple[int, int] | None = None
    managed_console: bool = False

    @property
    def db_path(self) -> Path:
        return self.data_dir / "agent.db"

    @property
    def stickers_dir(self) -> Path:
        return self.data_dir / "stickers"

    @property
    def media_dir(self) -> Path:
        return self.data_dir / "media"

    @classmethod
    def from_env(cls, env_file: Path | None = None) -> "AgentConfig":
        if env_file is not None:
            _load_dotenv(env_file)
        else:
            _load_dotenv(Path.cwd() / ".env")

        heartflow_mode = os.getenv("AGENT_HEARTFLOW_MODE", "soft").strip().lower()
        if heartflow_mode not in ("legacy", "shadow", "soft"):
            heartflow_mode = "soft"
        heartflow_talk_value = max(
            0.0, min(1.0, float(os.getenv("AGENT_HEARTFLOW_TALK_VALUE", "0.85")))
        )
        heartflow_view_floor = max(
            0.0, min(1.0, float(os.getenv("AGENT_HEARTFLOW_VIEW_FLOOR", "0.20")))
        )
        heartflow_silence_wake = os.getenv(
            "AGENT_HEARTFLOW_SILENCE_WAKE", "0"
        ).strip().lower() in ("1", "true", "on", "yes")

        def flag(name, default):
            return os.getenv(name, default).strip().lower() in ("1", "true", "yes", "on")

        return cls(
            dashscope_api_key=os.getenv("DASHSCOPE_API_KEY", "").strip(),
            voice_input=flag("VOICE_INPUT_ENABLED", "1"),
            voice_output=flag("VOICE_OUTPUT_ENABLED", "1"),
            voice_group_all=flag("VOICE_GROUP_TRANSCRIBE_ALL", "0"),
            voice_max_duration=max(1, min(30, int(os.getenv("VOICE_MAX_DURATION", "30")))),
            voice_id=os.getenv("VOICE_ID", "longanyang").strip() or "longanyang",
            provider=os.getenv("AGENT_PROVIDER", "codex").strip().lower(),
            codex_auth_path=Path(os.getenv("CODEX_AUTH_PATH", "~/.codex/auth.json")).expanduser(),
            codex_model=os.getenv("CODEX_MODEL", "gpt-5.3-codex").strip(),
            codex_reasoning_effort=os.getenv("CODEX_REASONING_EFFORT", "low").strip(),
            codex_url=os.getenv(
                "CODEX_URL", "https://chatgpt.com/backend-api/codex/responses"
            ).strip(),
            openai_base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").strip().rstrip("/"),
            openai_api_key=os.getenv("OPENAI_API_KEY", "").strip(),
            openai_model=os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip(),
            host=os.getenv("AGENT_HOST", "127.0.0.1").strip(),
            port=int(os.getenv("AGENT_PORT", "8787")),
            agent_token=os.getenv("WECHAT_AGENT_TOKEN", "").strip(),
            budget_daily=os.getenv("AGENT_BUDGET_DAILY", "5"),
            budget_monthly=os.getenv("AGENT_BUDGET_MONTHLY", "50"),
            group_budgets=os.getenv("AGENT_GROUP_BUDGETS", "{}"),
            budget_holidays=os.getenv("AGENT_BUDGET_HOLIDAYS", ""),
            admin_user_id=os.getenv("WECHAT_ADMIN_ID", "").strip(),
            data_dir=Path(os.getenv("AGENT_DATA_DIR", "./data")).expanduser(),
            personas_dir=Path(os.getenv("AGENT_PERSONAS_DIR", "./personas")).expanduser(),
            skills_dir=Path(os.getenv("AGENT_SKILLS_DIR", "./skills")).expanduser(),
            default_persona=os.getenv("AGENT_DEFAULT_PERSONA", "assistant").strip(),
            max_model_turns=int(os.getenv("AGENT_MAX_MODEL_TURNS", "8")),
            max_tool_calls=int(os.getenv("AGENT_MAX_TOOL_CALLS", "12")),
            turn_timeout_s=float(os.getenv("AGENT_TURN_TIMEOUT_S", "45")),
            history_max_turns=int(os.getenv("AGENT_HISTORY_MAX_TURNS", "24")),
            history_max_chars=int(os.getenv("AGENT_HISTORY_MAX_CHARS", "24000")),
            group_cooldown_s=float(os.getenv("AGENT_GROUP_COOLDOWN_S", "6")),
            group_hourly_cap=int(os.getenv("AGENT_GROUP_HOURLY_CAP", "40")),
            command_lease_s=float(os.getenv("AGENT_COMMAND_LEASE_S", "25")),
            burst_quiet_s=float(os.getenv("AGENT_BURST_QUIET_S", "0")),
            burst_max_wait_s=float(os.getenv("AGENT_BURST_MAX_WAIT_S", "4")),
            empty_mention_quiet_s=float(os.getenv("AGENT_EMPTY_MENTION_QUIET_S", "2.5")),
            stale_event_s=float(os.getenv("AGENT_STALE_EVENT_S", "0")),
            output_dedup_window_s=float(os.getenv("AGENT_OUTPUT_DEDUP_WINDOW_S", "45")),
            group_prompt_dedup_window_s=float(os.getenv("AGENT_GROUP_PROMPT_DEDUP_WINDOW_S", "15")),
            planner_model=os.getenv("AGENT_PLANNER_MODEL", "").strip(),
            heartflow_mode=heartflow_mode,
            heartflow_talk_value=heartflow_talk_value,
            heartflow_view_floor=heartflow_view_floor,
            heartflow_silence_wake=heartflow_silence_wake,
            image_batch_enabled=os.getenv("AGENT_IMAGE_BATCH", "1").strip().lower()
            not in ("0", "false", "off", "no"),
            link_merge_forward=os.getenv("AGENT_LINK_MERGE_FORWARD", "1").strip().lower()
            not in ("0", "false", "off", "no"),
            link_merge_forward_staging_chat=os.getenv(
                "AGENT_FORWARD_STAGING_CHAT", ""
            ).strip(),
            max_video_mb=max(0, min(200, int(os.getenv("AGENT_MAX_VIDEO_MB", "100")))),
            video_target_mb=max(0, min(100, int(os.getenv("AGENT_VIDEO_TARGET_MB", "14")))),
            video_send_max_mb=max(
                1, min(200, int(os.getenv("AGENT_VIDEO_SEND_MAX_MB", str(DEFAULT_VIDEO_SEND_MAX_MB))))
            ),
            video_max_duration_s=max(0, min(3600, int(os.getenv("AGENT_VIDEO_MAX_DURATION_S", "480")))),
            bilibili_video_max_duration_s=max(
                0, min(1800, int(os.getenv("AGENT_BILIBILI_VIDEO_MAX_DURATION_S", "300")))
            ),
            auto_url_async=os.getenv("AGENT_AUTO_URL_ASYNC", "1").strip().lower()
            not in ("0", "false", "off", "no"),
            url_cache_ttl_s=max(0.0, float(os.getenv("AGENT_URL_CACHE_TTL_S", "3600"))),
            auto_url_dedup_window_s=max(0.0, float(os.getenv("AGENT_AUTO_URL_DEDUP_WINDOW_S", "1800"))),
            in_dialog_window_s=float(os.getenv("AGENT_IN_DIALOG_WINDOW_S", "120")),
            proactive_cooldown_s=float(os.getenv("AGENT_PROACTIVE_COOLDOWN_S", "60")),
            repeater_min_senders=max(2, int(os.getenv("AGENT_REPEATER_MIN_SENDERS", "3"))),
            ambient_probe_every_n=max(2, int(os.getenv("AGENT_AMBIENT_PROBE_EVERY_N", "4"))),
            media_max_bytes=int(os.getenv("AGENT_MEDIA_MAX_BYTES", str(500 * 1024 * 1024))),
            media_max_age_s=float(os.getenv("AGENT_MEDIA_MAX_AGE_S", str(7 * 86400))),
            auto_image_caption=os.getenv("AGENT_AUTO_IMAGE_CAPTION", "1").strip().lower() not in ("0", "false", "off", "no"),
            diagnosis_interval_s=float(os.getenv("AGENT_DIAGNOSIS_INTERVAL_S", "3600")),
            diagnosis_first_lookback_messages=max(
                1, int(os.getenv("AGENT_DIAGNOSIS_FIRST_LOOKBACK_MESSAGES", "200"))
            ),
            diagnosis_scan_max_messages=max(
                1, int(os.getenv("AGENT_DIAGNOSIS_SCAN_MAX_MESSAGES", "400"))
            ),
            diagnosis_max_turns_per_scope=max(
                1, int(os.getenv("AGENT_DIAGNOSIS_MAX_TURNS_PER_SCOPE", "20"))
            ),
            double_reply_window_s=max(
                0.0, float(os.getenv("AGENT_DOUBLE_REPLY_WINDOW_S", "10"))
            ),
            consolidation_interval_s=float(
                os.getenv("AGENT_CONSOLIDATION_INTERVAL_S", "3600")
            ),
            consolidation_max_groups=int(os.getenv("AGENT_CONSOLIDATION_MAX_GROUPS", "5")),
            sandbox_bay_url=os.getenv("SANDBOX_BAY_URL", "").strip().rstrip("/"),
            sandbox_bay_token=os.getenv("SANDBOX_BAY_TOKEN", "").strip(),
            sandbox_profile=os.getenv("SANDBOX_PROFILE", "python-default").strip() or "python-default",
            sandbox_ttl_s=max(60, int(os.getenv("SANDBOX_TTL_S", "900"))),
            sandbox_timeout_s=min(60, max(1, int(os.getenv("SANDBOX_TIMEOUT_S", "20")))),
        )
