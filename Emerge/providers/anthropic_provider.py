"""Claude Messages with lossless signed thinking and multimodal tool results."""

import hashlib
import json

from anthropic import AsyncAnthropic
from loguru import logger

from Emerge.providers.base import (
    LLMResponse,
    NativeProvider,
    ToolCallRequest,
    content_parts,
    parse_arguments,
)
from Emerge.providers.streaming import MessagesAccumulator


class AnthropicProvider(NativeProvider):
    provider_name = "anthropic"
    api_mode = "messages"

    def __init__(self, config, default_model):
        super().__init__(config, default_model)
        self.thinking = config.thinking
        self._client = AsyncAnthropic(
            api_key=config.api_key,
            base_url=config.api_base.rstrip("/").removesuffix("/v1"),
            timeout=config.timeout,
            default_headers=config.extra_headers,
            max_retries=0,
        )

    def required_tool_choice(self):
        # Forced tools can suppress adaptive thinking or be rejected by the model.
        return "required" if self.thinking.type == "disabled" else "auto"

    @staticmethod
    def _prefix(system, messages, tools):
        payload = json.dumps([system, tools or [], messages], sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(payload.encode()).hexdigest()

    async def chat(
        self,
        messages,
        tools=None,
        model=None,
        max_tokens=8192,
        temperature=None,
        reasoning_effort=None,
        tool_choice=None,
    ):
        model = model or self.default_model
        definitions = [
            {
                "name": t["function"]["name"],
                "description": t["function"].get("description", ""),
                "input_schema": t["function"]["parameters"],
            }
            for t in tools or []
        ]
        system, converted = self._messages(messages, model, definitions)
        params = dict(model=model, max_tokens=max_tokens, messages=converted)
        if system:
            params["system"] = system
        if self.thinking.type == "enabled" and self.thinking.budget_tokens >= max_tokens:
            raise ValueError("Claude thinking.budgetTokens must be smaller than maxTokens")
        if self.thinking.type == "enabled" and (
            tool_choice == "required" or isinstance(tool_choice, dict)
        ):
            raise ValueError("Claude manual thinking requires tool_choice=auto or none")
        if reasoning_effort in {"none", "minimal"}:
            raise ValueError("Claude reasoningEffort must be low/medium/high/xhigh/max or null")
        params["thinking"] = self.thinking.model_dump(exclude_none=True)
        if reasoning_effort is not None:
            params["output_config"] = {"effort": reasoning_effort}
        if temperature is not None:
            if self.thinking.type != "disabled":
                raise ValueError("Configure Claude temperature only when thinking.type=disabled")
            params["temperature"] = temperature
        if tools:
            params["tools"] = definitions
            params["tool_choice"] = (
                {"type": "tool", "name": tool_choice["function"]["name"]}
                if isinstance(tool_choice, dict)
                else {"type": "any" if tool_choice == "required" else tool_choice or "auto"}
            )
        raw = await self._request(self._client.messages, params, MessagesAccumulator)
        result = self._parse(raw, model)
        prefix = self._prefix(system, converted, definitions)
        for item in result.native_items:
            item["prefix"] = prefix
        return result

    def _parse(self, raw, model):
        blocks = raw["content"]
        finish = {
            "end_turn": "stop",
            "stop_sequence": "stop",
            "tool_use": "tool_calls",
            "max_tokens": "length",
            "refusal": "content_filter",
        }.get(raw["stop_reason"], "error")
        complete = finish in {"stop", "tool_calls"}
        calls = (
            [
                ToolCallRequest(b["id"], b["name"], b["input"])
                for b in blocks
                if b["type"] == "tool_use"
            ]
            if complete
            else []
        )
        if any(
            not call.id or not call.name or not isinstance(call.arguments, dict) for call in calls
        ):
            raise ValueError("Claude returned an incomplete tool call")
        usage = raw.get("usage") or {}
        cached = usage.get("cache_read_input_tokens") or 0
        cache_write = usage.get("cache_creation_input_tokens") or 0
        prompt = (usage.get("input_tokens") or 0) + cached + cache_write
        completion = usage.get("output_tokens") or 0
        return LLMResponse(
            content="".join(b["text"] for b in blocks if b["type"] == "text") or None,
            tool_calls=calls,
            finish_reason=finish,
            native_items=self.wrap_native(blocks, model) if complete else [],
            usage={
                "prompt_tokens": prompt,
                "completion_tokens": completion,
                "total_tokens": prompt + completion,
                "cached_tokens": cached,
                "cache_creation_tokens": cache_write,
            },
        )

    def _messages(self, messages: list[dict], model: str, tools=None) -> tuple[str, list[dict]]:
        system = "\n\n".join(
            p["text"]
            for m in messages
            if m["role"] in {"system", "developer"}
            for p in content_parts(m.get("content"))
            if p["type"] == "text" and p["text"]
        )
        converted, tool_images = [], []
        for message in messages:
            role = message["role"]
            if role != "tool" and tool_images:
                converted[-1]["content"].extend(tool_images)
                tool_images = []
            parts = []
            for part in content_parts(message.get("content")):
                if part["type"] == "text":
                    if part["text"]:
                        parts.append({"type": "text", "text": part["text"]})
                elif part["type"] == "image_url":
                    url = part["image_url"]["url"]
                    if url.startswith("data:"):
                        header, data = url.split(",", 1)
                        if not header.endswith(";base64"):
                            raise ValueError("Claude image data URLs must use base64")
                        source = {"type": "base64", "media_type": header[5:-7], "data": data}
                    else:
                        source = {"type": "url", "url": url}
                    parts.append({"type": "image", "source": source})
                else:
                    raise ValueError(f"Unsupported message content: {part['type']}")
            if role in {"system", "developer"}:
                continue
            if role == "assistant":
                native = self.native_content(message, model)
                if native:
                    saved_prefix = next(
                        (
                            item.get("prefix")
                            for item in message.get("native_items", [])
                            if item.get("scope") == self.scope and item.get("prefix")
                        ),
                        None,
                    )
                    if saved_prefix and saved_prefix != self._prefix(system, converted, tools):
                        # Dynamic robot state, history compaction, or tool edits
                        # invalidate signatures bound to the preceding context.
                        if any(b["type"] in {"thinking", "redacted_thinking"} for b in native):
                            logger.info(
                                "Claude context changed; omitting thinking bound to the old prefix"
                            )
                        native = [
                            b for b in native if b["type"] not in {"thinking", "redacted_thinking"}
                        ]
                    parts = native
                else:
                    # Legacy unsigned/unscoped blocks cannot be safely replayed.
                    parts = list(parts)
                    parts.extend(
                        {
                            "type": "tool_use",
                            "id": call["id"],
                            "name": call["function"]["name"],
                            "input": parse_arguments(call["function"]["arguments"]),
                        }
                        for call in message.get("tool_calls", [])
                    )
            elif role == "tool":
                if any(p["type"] == "image" for p in parts):
                    tool_images.extend(parts)
                parts = [
                    {
                        "type": "tool_result",
                        "tool_use_id": message["tool_call_id"],
                        "content": "\n".join(p["text"] for p in parts if p["type"] == "text")
                        or "(empty)",
                    }
                ]
                role = "user"
            if not parts:
                parts = [{"type": "text", "text": "(empty)"}]
            if converted and converted[-1]["role"] == role:
                converted[-1]["content"].extend(parts)
            else:
                # Copy the list so merging consecutive roles never mutates saved native items.
                converted.append({"role": role, "content": list(parts)})
        if tool_images:
            converted[-1]["content"].extend(tool_images)
        return system, converted
