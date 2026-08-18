"""Chat backend for OpenAI-compatible servers: vLLM, Ollama, llama.cpp, TGI, SGLang.

httpx rather than the openai SDK because these servers differ in small ways (some
reject `response_format`, some have no native tool calling) and we want to fall
back rather than blow up.
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from collections.abc import Iterator, Sequence
from typing import Any

import httpx

from agentic_rag.llm.base import (
    BaseLLM,
    ChatMessage,
    LLMResponse,
    ToolCall,
    ToolSpec,
    Usage,
    parse_json_loose,
)

log = logging.getLogger(__name__)

_TOOL_PROTOCOL_PROMPT = """
You can call tools. To call one, reply with ONLY a JSON object of this shape:
{"tool": "<tool_name>", "arguments": {...}}
To answer the user directly, reply with ONLY:
{"tool": "final_answer", "arguments": {"answer": "<your answer>"}}

Available tools:
{tools}
""".strip()


class OpenAICompatLLM(BaseLLM):
    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "EMPTY",
        *,
        temperature: float = 0.1,
        max_tokens: int = 1024,
        timeout_s: float = 120.0,
        native_tool_calling: bool = True,
        max_retries: int = 3,
        client: httpx.Client | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.native_tool_calling = native_tool_calling
        self.max_retries = max_retries
        self._client = client or httpx.Client(
            timeout=httpx.Timeout(timeout_s, connect=10.0),
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
        )
        # Flipped off permanently the first time a server rejects the feature.
        self._supports_json_mode = True

    # ------------------------------------------------------------------ chat
    def chat(
        self,
        messages: Sequence[ChatMessage],
        *,
        tools: Sequence[ToolSpec] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        json_mode: bool = False,
    ) -> LLMResponse:
        started = time.perf_counter()
        use_prompted_tools = bool(tools) and not self.native_tool_calling
        outbound = list(messages)
        if use_prompted_tools:
            outbound = _inject_tool_protocol(outbound, tools or [])

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [m.to_openai() for m in outbound],
            "temperature": self.temperature if temperature is None else temperature,
            "max_tokens": max_tokens or self.max_tokens,
        }
        if tools and not use_prompted_tools:
            payload["tools"] = [t.to_openai() for t in tools]
            payload["tool_choice"] = "auto"
        if (json_mode or use_prompted_tools) and self._supports_json_mode:
            payload["response_format"] = {"type": "json_object"}

        data = self._post("/chat/completions", payload)
        choice = (data.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        content = (message.get("content") or "").strip()
        tool_calls = _parse_native_tool_calls(message)

        if use_prompted_tools and not tool_calls:
            tool_calls, content = _parse_prompted_tool_call(content)

        usage_raw = data.get("usage") or {}
        return LLMResponse(
            content=content,
            tool_calls=tool_calls,
            usage=Usage(
                prompt_tokens=int(usage_raw.get("prompt_tokens") or 0),
                completion_tokens=int(usage_raw.get("completion_tokens") or 0),
            ),
            finish_reason=choice.get("finish_reason") or "stop",
            model=data.get("model") or self.model,
            latency_ms=(time.perf_counter() - started) * 1000,
        )

    # ---------------------------------------------------------------- stream
    def stream(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> Iterator[str]:
        payload = {
            "model": self.model,
            "messages": [m.to_openai() for m in messages],
            "temperature": self.temperature if temperature is None else temperature,
            "max_tokens": max_tokens or self.max_tokens,
            "stream": True,
        }
        with self._client.stream(
            "POST", f"{self.base_url}/chat/completions", json=payload
        ) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if not line or not line.startswith("data:"):
                    continue
                chunk = line[len("data:") :].strip()
                if chunk == "[DONE]":
                    break
                try:
                    delta = json.loads(chunk)["choices"][0].get("delta") or {}
                except (json.JSONDecodeError, KeyError, IndexError):
                    continue
                piece = delta.get("content")
                if piece:
                    yield piece

    # ----------------------------------------------------------------- http
    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        last_error: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                response = self._client.post(url, json=payload)
                if response.status_code == 400 and "response_format" in payload:
                    # server has no JSON mode; drop it and retry once
                    log.warning("server rejected response_format; disabling json mode")
                    self._supports_json_mode = False
                    payload.pop("response_format", None)
                    continue
                response.raise_for_status()
                return response.json()
            except (httpx.HTTPStatusError, httpx.TransportError) as exc:
                last_error = exc
                status = getattr(getattr(exc, "response", None), "status_code", None)
                if status is not None and status < 500 and status != 429:
                    raise
                sleep_s = min(2**attempt, 8)
                log.warning("LLM call failed (%s); retrying in %ss", exc, sleep_s)
                time.sleep(sleep_s)
        raise RuntimeError(f"LLM request to {url} failed after {self.max_retries} attempts") from last_error

    def health(self) -> bool:
        try:
            response = self._client.get(f"{self.base_url}/models", timeout=5.0)
            return response.status_code < 500
        except httpx.HTTPError:
            return False


# --------------------------------------------------------------- parsing helpers
def _parse_native_tool_calls(message: dict[str, Any]) -> list[ToolCall]:
    calls: list[ToolCall] = []
    for raw in message.get("tool_calls") or []:
        fn = raw.get("function") or {}
        args = fn.get("arguments")
        if isinstance(args, str):
            args = parse_json_loose(args, default={}) or {}
        calls.append(
            ToolCall(
                id=raw.get("id") or f"call_{uuid.uuid4().hex[:8]}",
                name=fn.get("name") or "",
                arguments=args if isinstance(args, dict) else {},
            )
        )
    return [c for c in calls if c.name]


def _parse_prompted_tool_call(content: str) -> tuple[list[ToolCall], str]:
    parsed = parse_json_loose(content, default=None)
    if not isinstance(parsed, dict) or "tool" not in parsed:
        return [], content
    name = str(parsed.get("tool"))
    args = parsed.get("arguments")
    args = args if isinstance(args, dict) else {}
    if name == "final_answer":
        return [], str(args.get("answer", content))
    return [ToolCall(id=f"call_{uuid.uuid4().hex[:8]}", name=name, arguments=args)], ""


def _inject_tool_protocol(
    messages: Sequence[ChatMessage], tools: Sequence[ToolSpec]
) -> list[ChatMessage]:
    rendered = "\n".join(
        f"- {t.name}: {t.description}\n  arguments schema: {json.dumps(t.parameters)}"
        for t in tools
    )
    protocol = _TOOL_PROTOCOL_PROMPT.replace("{tools}", rendered)
    out = list(messages)
    if out and out[0].role == "system":
        out[0] = ChatMessage(role="system", content=f"{out[0].content}\n\n{protocol}")
    else:
        out.insert(0, ChatMessage(role="system", content=protocol))
    return out
