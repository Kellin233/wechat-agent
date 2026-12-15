"""Single entry point to register all Phase 1 + Phase 2 tools on a ToolRegistry."""

from __future__ import annotations

from wechat_agent.config import AgentConfig
from wechat_agent.core.tools import ToolRegistry
from wechat_agent.core.voice import register_voice_tools
from wechat_agent.tools.analytics import register_analytics_tools
from wechat_agent.tools.builtin import register_builtin_tools
from wechat_agent.tools.core_primitives import register_core_primitives
from wechat_agent.tools.games import register_game_tools
from wechat_agent.tools.permissions import register_permission_tools
from wechat_agent.tools.quotes import register_quote_tools
from wechat_agent.tools.sandbox import register_sandbox_tools
from wechat_agent.tools.schedule_tools import register_schedule_tools
from wechat_agent.tools.stickers import register_sticker_tools
from wechat_agent.tools.web import register_web_tools


def register_all_tools(registry: ToolRegistry, *, config: AgentConfig) -> None:
    register_builtin_tools(
        registry,
        personas_dir=config.personas_dir,
        default_persona=config.default_persona,
    )
    register_voice_tools(registry)
    register_quote_tools(registry)
    register_analytics_tools(registry)
    register_web_tools(registry)
    register_game_tools(registry)
    register_sticker_tools(registry)
    register_schedule_tools(registry)
    register_permission_tools(registry)
    register_core_primitives(registry)
    register_sandbox_tools(registry)
