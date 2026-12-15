"""Minimal stateless LLMProvider interface."""

from __future__ import annotations

import time
from functools import wraps

import httpx

from typing import Any, Protocol, Sequence

from wechat_agent.types import LLMResponse


class LLMProvider(Protocol):
    """Unified stateless interface for both Codex Responses API and OpenAI-compatible APIs."""

    def chat(
        self,
        *,
        instructions: str,
        messages: Sequence[dict[str, Any]],
        tools: Sequence[dict[str, Any]] = (),
        timeout_s: float = 40.0,
        session_key: str = "",
    ) -> LLMResponse: ...


CONNECTION_ERRORS = (httpx.ConnectError, httpx.ConnectTimeout)


def retry_connection(chat):
    """Retry only connection establishment, never replay a partially read response."""
    @wraps(chat)
    def wrapped(self, *, timeout_s=40.0, **kwargs):
        deadline = time.monotonic() + timeout_s
        remaining = timeout_s
        for delay in (0.3, 0.9, None):
            try:
                return chat(self, timeout_s=remaining, **kwargs)
            except CONNECTION_ERRORS:
                if delay is None or deadline - time.monotonic() <= delay:
                    raise
                time.sleep(delay)
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise
    return wrapped
