"""Common response contract, retries, and transport policy for native SDK adapters."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import time
from abc import ABC, abstractmethod
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import timezone
from email.utils import parsedate_to_datetime
from typing import Any

import anthropic
import httpx
import openai
from loguru import logger


@dataclass
class ToolCallRequest:
    id: str
    name: str
    arguments: dict[str, Any]

    def to_openai_tool_call(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "type": "function",
            "function": {
                "name": self.name,
                "arguments": json.dumps(self.arguments, ensure_ascii=False),
            },
        }


@dataclass
class LLMResponse:
    content: str | None
    tool_calls: list[ToolCallRequest] = field(default_factory=list)
    finish_reason: str = "stop"
    usage: dict[str, int] = field(default_factory=dict)
    reasoning_content: str | None = None
    thinking_blocks: list[dict] | None = None
    # Opaque provider output, scoped to endpoint/account, protocol, and model.
    native_items: list[dict[str, Any]] = field(default_factory=list)

    @property
    def has_tool_calls(self) -> bool:
        return bool(self.tool_calls)


@dataclass(frozen=True)
class GenerationSettings:
    temperature: float | None = None
    max_tokens: int = 8192
    reasoning_effort: str | None = None


def parse_arguments(raw: str) -> dict[str, Any]:
    arguments = json.loads(raw or "{}")
    if not isinstance(arguments, dict):
        raise ValueError("Tool arguments must be a JSON object")
    return arguments


def content_parts(content: Any) -> list[dict]:
    if isinstance(content, str):
        return [{"type": "text", "text": content}] if content else []
    if isinstance(content, dict):
        return [content]
    return content or []


# Error kinds that a retry cannot fix; every other in-band error is treated as
# transient, because gateways report overload, rate limits and outages with
# their own ad-hoc kinds (or none) inside an otherwise successful response.
_PERMANENT_ERROR_KINDS = frozenset({
    "invalid_request_error",
    "authentication_error",
    "permission_error",
    "not_found_error",
    "invalid_api_key",
    "insufficient_quota",
    "context_length_exceeded",
    "billing_error",
})


class ProviderResponseError(RuntimeError):
    """An error carried inside a successful HTTP response or SSE stream."""

    def __init__(self, error: dict):
        self.body = error
        kind = error.get("type") or error.get("code")
        self.kind = str(kind) if kind else None
        self.status_code = {
            "overloaded_error": 529,
            "rate_limit_error": 429,
            "invalid_request_error": 400,
            "api_error": 500,
        }.get(kind)
        self.transient = (
            self.kind not in _PERMANENT_ERROR_KINDS
            and error.get("code") not in _PERMANENT_ERROR_KINDS
            and self.status_code != 400
        )
        message = str(error.get("message") or kind or "Provider returned an error")
        super().__init__(f"[{self.kind}] {message}" if self.kind else message)


def unsupported_stream_parameter(exc: Exception) -> str | None:
    """Only explicit parameter rejection warrants a transport downgrade."""
    if getattr(exc, "status_code", None) not in {400, 422, 501}:
        return None
    body = getattr(exc, "body", None)
    if isinstance(body, dict) and isinstance(body.get("error"), dict):
        body = body["error"]
    body = body if isinstance(body, dict) else {}
    message = str(body.get("message") or exc).lower()
    param = str(body.get("param") or "").lower()
    code = str(body.get("code") or "").lower()
    rejection = code in {"unsupported_parameter", "unsupported_value", "unknown_parameter"} or any(
        phrase in message
        for phrase in (
            "not support",
            "unsupported",
            "not implemented",
            "not allowed",
            "unknown parameter",
            "unrecognized",
            "extra inputs are not permitted",
        )
    )
    if not rejection:
        return None
    if "stream_options" in param or "stream_options" in message or "include_usage" in message:
        return "stream_options"
    if (
        param == "stream"
        or "streaming" in message
        or "'stream'" in message
        or '"stream"' in message
        or "stream is" in message
    ):
        return "stream"
    return None


class LLMProvider(ABC):
    _SENTINEL = object()
    _MAX_RETRIES = 5
    # Waits before retries 1..5; long enough to ride out a gateway rate limit.
    _RETRY_DELAYS_S = (2.0, 6.0, 18.0, 54.0, 60.0)
    _MAX_RETRY_AFTER_S = 120.0

    def __init__(self, api_key: str | None = None, api_base: str | None = None):
        self.api_key = api_key
        self.api_base = api_base
        self.generation = GenerationSettings()
        self.stream_mode = "auto"

    @abstractmethod
    async def chat(
        self,
        messages,
        tools=None,
        model=None,
        max_tokens=8192,
        temperature=None,
        reasoning_effort=None,
        tool_choice=None,
    ) -> LLMResponse: ...

    @abstractmethod
    def get_default_model(self) -> str: ...

    async def aclose(self) -> None:
        """Release provider-owned resources."""

    def required_tool_choice(self):
        return "required"

    def _error_detail(self, exc: Exception) -> str:
        """Keep SDK-wrapped transport causes without logging credentials or locals."""
        parts = [str(exc) or type(exc).__name__]
        seen = {id(exc)}
        current = exc
        while len(parts) < 8:
            cause = current.__cause__ or current.__context__
            if cause is None or id(cause) in seen:
                break
            seen.add(id(cause))
            name = f"{type(cause).__module__}.{type(cause).__name__}"
            message = str(cause)
            parts.append(f"{name}: {message}" if message else name)
            current = cause
        detail = " <- ".join(parts)
        if self.api_key:
            detail = detail.replace(self.api_key, "[redacted]")
        return detail[:1600]

    def _retry_delay(self, exc: Exception, attempt: int) -> float:
        """Honor seconds or HTTP-date Retry-After values within the wait cap."""
        delay = self._RETRY_DELAYS_S[min(attempt, len(self._RETRY_DELAYS_S) - 1)]
        response = getattr(exc, "response", None)
        headers = getattr(response, "headers", None)
        if headers is not None:
            value = headers.get("retry-after", "")
            try:
                retry_after = float(value)
            except (TypeError, ValueError):
                try:
                    retry_at = parsedate_to_datetime(value)
                    if retry_at.tzinfo is None:
                        retry_at = retry_at.replace(tzinfo=timezone.utc)
                    retry_after = retry_at.timestamp() - time.time()
                except (TypeError, ValueError, OverflowError):
                    retry_after = 0.0
            if math.isfinite(retry_after) and retry_after > 0:
                delay = max(delay, min(retry_after, self._MAX_RETRY_AFTER_S))
        return delay

    async def chat_with_retry(
        self,
        messages,
        tools=None,
        model=None,
        max_tokens=_SENTINEL,
        temperature=_SENTINEL,
        reasoning_effort=_SENTINEL,
        tool_choice=None,
    ) -> LLMResponse:
        from Emerge.providers.streaming import AttemptState, attempt_state

        kwargs = dict(
            messages=messages,
            tools=tools,
            model=model,
            tool_choice=tool_choice,
            max_tokens=self.generation.max_tokens if max_tokens is self._SENTINEL else max_tokens,
            temperature=self.generation.temperature
            if temperature is self._SENTINEL
            else temperature,
            reasoning_effort=self.generation.reasoning_effort
            if reasoning_effort is self._SENTINEL
            else reasoning_effort,
        )
        state = AttemptState()
        token = attempt_state.set(state)
        try:
            for attempt in range(self._MAX_RETRIES + 1):
                attempt_started = time.monotonic()
                try:
                    return await self.chat(**kwargs)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    status = getattr(exc, "status_code", None)
                    detail = self._error_detail(exc)
                    elapsed = time.monotonic() - attempt_started
                    permanent = (
                        isinstance(exc, ProviderResponseError) and not exc.transient
                    ) or (
                        isinstance(exc, openai.APIError)
                        and (exc.code in _PERMANENT_ERROR_KINDS or exc.type in _PERMANENT_ERROR_KINDS)
                    )
                    transient = not permanent and (
                        status in {408, 409, 429, 500, 502, 503, 504, 529}
                        or isinstance(
                            exc,
                            (
                                openai.APIConnectionError,
                                anthropic.APIConnectionError,
                                httpx.TransportError,
                            ),
                        )
                        or (isinstance(exc, ProviderResponseError) and exc.transient)
                    )
                    if state.started or not transient or attempt == self._MAX_RETRIES:
                        logger.error(
                            "Model request failed (attempt {}/{}, status {}, elapsed {:.3f}s): {}: {}",
                            attempt + 1,
                            self._MAX_RETRIES + 1,
                            status,
                            elapsed,
                            type(exc).__name__,
                            detail,
                        )
                        return LLMResponse(
                            content=f"Error calling LLM ({type(exc).__name__}): {detail}",
                            finish_reason="error",
                        )
                    delay = self._retry_delay(exc, attempt)
                    logger.warning(
                        "Retrying model request before output (attempt {}, status {}, elapsed {:.3f}s, "
                        "next try in {:.0f}s): {}: {}",
                        attempt + 1,
                        status,
                        elapsed,
                        delay,
                        type(exc).__name__,
                        detail,
                    )
                    await asyncio.sleep(delay)
        finally:
            attempt_state.reset(token)

    async def chat_with_stream(self, *, on_delta, **kwargs) -> LLMResponse:
        from Emerge.providers.streaming import TextSink, text_sink

        token = text_sink.set(TextSink(on_delta))
        try:
            return await self.chat_with_retry(**kwargs)
        finally:
            text_sink.reset(token)


class NativeProvider(LLMProvider):
    """Shared SDK transport; all accumulated/native state is request-local."""

    provider_name: str
    api_mode: str
    _CAPABILITY_TTL = 300.0

    def __init__(self, config, default_model: str):
        super().__init__(config.api_key, config.api_base)
        self.default_model = default_model
        self.scope = hashlib.sha256(
            f"{config.api_base.rstrip('/')}\0{config.api_key}".encode()
        ).hexdigest()
        self._capabilities: dict[tuple, tuple[float, bool, bool]] = {}

    def get_default_model(self) -> str:
        return self.default_model

    async def aclose(self) -> None:
        await self._client.close()

    def native_content(self, message: dict, model: str) -> list[dict]:
        return [
            deepcopy(item["data"])
            for item in message.get("native_items", [])
            if (item.get("provider"), item.get("api_mode"), item.get("model"), item.get("scope"))
            == (self.provider_name, self.api_mode, model, self.scope)
        ]

    def wrap_native(self, items: list[dict], model: str) -> list[dict]:
        return [
            {
                "provider": self.provider_name,
                "api_mode": self.api_mode,
                "model": model,
                "scope": self.scope,
                "data": deepcopy(item),
            }
            for item in items
        ]

    async def _request(self, resource, params: dict, accumulator_cls):
        from Emerge.providers.streaming import AttemptState, attempt_state, iter_sse, text_sink

        # Cache request capabilities, never prompts, outputs, or credentials.
        shape = (
            self.api_mode,
            params["model"],
            bool(params.get("tools")),
            json.dumps(params.get("tool_choice"), sort_keys=True),
            json.dumps(params.get("output_config"), sort_keys=True),
            json.dumps(
                params.get("thinking") or params.get("reasoning") or params.get("reasoning_effort"),
                sort_keys=True,
            ),
        )
        cached = self._capabilities.get(shape)
        if cached and cached[0] < time.monotonic():
            self._capabilities.pop(shape, None)
            cached = None
        use_stream = self.stream_mode != "off" and not (
            self.stream_mode == "auto" and cached and not cached[1]
        )
        use_options = self.api_mode == "chat_completions" and not (cached and not cached[2])
        state = attempt_state.get() or AttemptState()
        sink = text_sink.get()
        for _ in range(3):  # optional stream_options removal, then stream=False
            request = dict(params, stream=use_stream)
            if use_stream and use_options:
                request["stream_options"] = {"include_usage": True}
            try:
                async with resource.with_streaming_response.create(**request) as response:
                    media = (
                        response.headers.get("content-type", "").split(";", 1)[0].strip().lower()
                    )
                    if media == "application/json" or media.endswith("+json"):
                        raw = await response.json()
                        if isinstance(raw, dict) and raw.get("error"):
                            raise ProviderResponseError(raw["error"])
                        accumulator_cls.validate_complete(raw)
                        actual_stream = False
                    elif media == "text/event-stream":
                        accumulator = accumulator_cls()
                        async for event in iter_sse(response):
                            if event.get("error") or event.get("type") == "error":
                                raise ProviderResponseError(event.get("error") or event)
                            delta, meaningful = accumulator.feed(event)
                            if meaningful:
                                state.started = True
                            if delta and sink and use_stream:
                                await sink.send(delta)
                        raw = accumulator.finish()
                        actual_stream = True
                    else:
                        raise ValueError(f"Unexpected model response Content-Type: {media!r}")
                if self.stream_mode == "auto":
                    if len(self._capabilities) >= 128:
                        self._capabilities.clear()
                    self._capabilities[shape] = (
                        time.monotonic() + self._CAPABILITY_TTL,
                        use_stream and actual_stream,
                        use_options,
                    )
                return raw
            except Exception as exc:
                if self.stream_mode != "auto" or state.started or not use_stream:
                    raise
                rejected = unsupported_stream_parameter(exc)
                if rejected == "stream_options" and use_options:
                    use_options = False
                    logger.info(
                        "Model endpoint rejects stream_options; retrying streaming without usage option"
                    )
                elif rejected == "stream":
                    use_stream = False
                    logger.info("Model endpoint rejects streaming; falling back to non-streaming")
                else:
                    raise
        raise RuntimeError("Streaming capability negotiation exhausted")
