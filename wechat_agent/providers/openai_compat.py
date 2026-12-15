"""Standard OpenAI-compatible Chat Completions HTTP provider.

Works out-of-the-box with DeepSeek, Qwen, OpenAI, Gemini OpenAI-compat, and local gateways.
"""

from __future__ import annotations

import json
from typing import Any, Sequence

import httpx

from wechat_agent.providers.base import retry_connection
from wechat_agent.types import LLMResponse, ToolCall
from wechat_agent.providers.tls import client_verify


class OpenAICompatProvider:
    billing = None

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._model = model
        self._client = httpx.Client(verify=client_verify())

    @retry_connection
    def chat(
        self,
        *,
        instructions: str,
        messages: Sequence[dict[str, Any]],
        tools: Sequence[dict[str, Any]] = (),
        timeout_s: float = 40.0,
        session_key: str = "",
    ) -> LLMResponse:
        full_messages: list[dict[str, Any]] = [
            {"role": "system", "content": instructions},
            *messages,
        ]
        body: dict[str, Any] = {
            "model": self._model,
            "messages": full_messages,
        }
        if tools:
            body["tools"] = list(tools)
            body["tool_choice"] = "auto"

        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        def send():
            resp = self._client.post(
                f"{self._base_url}/chat/completions", headers=headers, json=body, timeout=timeout_s,
            )
            if resp.status_code >= 400:
                error = RuntimeError(f"OpenAI-compat HTTP {resp.status_code}: {resp.text[:300]}")
                error.rejected = resp.status_code < 500
                raise error
            return resp.json()

        data = self.billing.chat(body, session_key, send) if self.billing else send()
        choice = (data.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        content = str(msg.get("content") or "").strip()

        parsed_calls: list[ToolCall] = []
        for raw_tc in msg.get("tool_calls") or ():
            fn = raw_tc.get("function") or {}
            raw_args = fn.get("arguments") or "{}"
            try:
                args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
            except Exception:
                args = {}
            parsed_calls.append(
                ToolCall(
                    call_id=str(raw_tc.get("id") or ""),
                    name=str(fn.get("name") or ""),
                    arguments=args if isinstance(args, dict) else {},
                )
            )

        usage = data.get("usage") or {}
        return LLMResponse(
            content=content,
            tool_calls=tuple(parsed_calls),
            finish_reason=str(choice.get("finish_reason") or ("tool_calls" if parsed_calls else "stop")),
            input_tokens=int(usage.get("prompt_tokens") or 0),
            output_tokens=int(usage.get("completion_tokens") or 0),
            raw_model=str(data.get("model") or self._model),
        )

    def close(self) -> None:
        self._client.close()
