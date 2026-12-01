"""Native OpenAI adapters for Responses and Chat Completions."""

from openai import AsyncOpenAI

from Emerge.providers.base import (
    LLMResponse,
    NativeProvider,
    ToolCallRequest,
    content_parts,
    parse_arguments,
)
from Emerge.providers.streaming import ChatAccumulator, ResponsesAccumulator


class OpenAIProvider(NativeProvider):
    provider_name = "openai"

    def __init__(self, config, default_model):
        super().__init__(config, default_model)
        self.reasoning_summary = config.reasoning_summary
        self._client = AsyncOpenAI(
            api_key=config.api_key,
            base_url=config.api_base,
            timeout=config.timeout,
            default_headers=config.extra_headers,
            max_retries=0,
        )

    def _responses_input(self, messages: list[dict], model: str) -> list[dict]:
        items, tool_images = [], []
        for message in messages:
            role = message["role"]
            if role != "tool" and tool_images:
                items.append({"role": "user", "content": tool_images})
                tool_images = []
            native = self.native_content(message, model)
            if role == "assistant" and native:
                items.extend(native)
                continue
            parts = []
            for part in content_parts(message.get("content")):
                if part["type"] == "text":
                    if part["text"]:
                        parts.append({"type": "input_text", "text": part["text"]})
                elif part["type"] == "image_url":
                    image = part["image_url"]
                    parts.append(
                        {
                            "type": "input_image",
                            "image_url": image["url"],
                            "detail": image.get("detail", "auto"),
                        }
                    )
                else:
                    raise ValueError(f"Unsupported message content: {part['type']}")
            text = "\n".join(p["text"] for p in parts if p["type"] == "input_text")
            if role == "tool":
                items.append(
                    {
                        "type": "function_call_output",
                        "call_id": message["tool_call_id"],
                        "output": text,
                    }
                )
                if any(p["type"] == "input_image" for p in parts):
                    tool_images.extend(parts)
            elif role == "assistant":
                if text:
                    items.append({"role": "assistant", "content": text})
                for call in message.get("tool_calls", []):
                    items.append(
                        {"type": "function_call", "call_id": call["id"], **call["function"]}
                    )
            else:
                items.append(
                    {"role": role, "content": parts or [{"type": "input_text", "text": "(empty)"}]}
                )
        if tool_images:
            items.append({"role": "user", "content": tool_images})
        return items

    def _chat_messages(self, messages: list[dict], model: str) -> list[dict]:
        items, tool_images = [], []
        for message in messages:
            role = message["role"]
            if role != "tool" and tool_images:
                items.append({"role": "user", "content": tool_images})
                tool_images = []
            native = self.native_content(message, model)
            if role == "assistant" and native:
                items.extend(native)
                continue
            parts = content_parts(message.get("content"))
            text = "\n".join(p["text"] for p in parts if p["type"] == "text")
            if role == "tool":
                items.append(
                    {
                        "role": "tool",
                        "tool_call_id": message["tool_call_id"],
                        "content": text or "(empty)",
                    }
                )
                if any(p["type"] == "image_url" for p in parts):
                    tool_images.extend(parts)
            elif role == "assistant":
                item = {"role": role, "content": text or None}
                if message.get("tool_calls"):
                    item["tool_calls"] = message["tool_calls"]
                items.append(item)
            else:
                items.append(
                    {
                        "role": role,
                        "content": parts
                        if any(p["type"] == "image_url" for p in parts)
                        else text or "(empty)",
                    }
                )
        if tool_images:
            items.append({"role": "user", "content": tool_images})
        return items

    def _parse(self, raw: dict, model: str) -> LLMResponse:
        calls, texts, reasoning = [], [], []
        usage = raw.get("usage") or {}
        if self.api_mode == "responses":
            if raw["status"] not in {"completed", "incomplete"}:
                raise RuntimeError(f"Responses request failed: {raw.get('error') or raw['status']}")
            finish = "stop"
            if raw["status"] == "incomplete":
                reason = (raw.get("incomplete_details") or {}).get("reason")
                finish = (
                    "length"
                    if reason == "max_output_tokens"
                    else "content_filter"
                    if reason == "content_filter"
                    else "error"
                )
            native = raw["output"] if finish == "stop" else []
            for item in raw["output"]:
                if item["type"] == "message":
                    for block in item["content"]:
                        if block["type"] == "output_text":
                            texts.append(block["text"])
                        elif block["type"] == "refusal":
                            texts.append(block["refusal"])
                            finish = "content_filter"
                elif item["type"] == "reasoning":
                    reasoning.extend(part["text"] for part in item.get("summary", []))
                elif item["type"] == "function_call" and raw["status"] == "completed":
                    calls.append(
                        ToolCallRequest(
                            item["call_id"], item["name"], parse_arguments(item["arguments"])
                        )
                    )
            prompt, completion = usage.get("input_tokens", 0), usage.get("output_tokens", 0)
            input_details, output_details = (
                usage.get("input_tokens_details") or {},
                usage.get("output_tokens_details") or {},
            )
        else:
            choice = raw["choices"][0]
            message = choice["message"]
            finish = choice.get("finish_reason") or "stop"
            native = [message] if finish in {"stop", "tool_calls"} else []
            if message.get("content") or message.get("refusal"):
                texts.append(message.get("content") or message["refusal"])
            if message.get("reasoning_content"):
                reasoning.append(message["reasoning_content"])
            if finish in {"stop", "tool_calls"}:
                for call in message.get("tool_calls") or []:
                    if not call["id"] or not call["function"]["name"]:
                        raise ValueError("Incomplete tool call")
                    calls.append(
                        ToolCallRequest(
                            call["id"],
                            call["function"]["name"],
                            parse_arguments(call["function"]["arguments"]),
                        )
                    )
            prompt, completion = usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)
            input_details, output_details = (
                usage.get("prompt_tokens_details") or {},
                usage.get("completion_tokens_details") or {},
            )
        if finish not in {"stop", "tool_calls"}:
            calls, native = [], []
        return LLMResponse(
            content="".join(texts) or None,
            tool_calls=calls,
            finish_reason="tool_calls" if calls else finish,
            reasoning_content="".join(reasoning) or None,
            native_items=self.wrap_native(native, model),
            usage={
                "prompt_tokens": prompt,
                "completion_tokens": completion,
                "total_tokens": prompt + completion,
                "cached_tokens": input_details.get("cached_tokens") or 0,
                "reasoning_tokens": output_details.get("reasoning_tokens") or 0,
            },
        )


class OpenAIResponsesProvider(OpenAIProvider):
    api_mode = "responses"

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
        params = dict(
            model=model,
            input=self._responses_input(messages, model),
            store=False,
            include=["reasoning.encrypted_content"],
            max_output_tokens=max_tokens,
        )
        if temperature is not None:
            params["temperature"] = temperature
        if reasoning_effort is not None:
            params["reasoning"] = {"effort": reasoning_effort}
        if self.reasoning_summary:
            params.setdefault("reasoning", {})["summary"] = self.reasoning_summary
        if tools:
            params["tools"] = [{"type": "function", **tool["function"]} for tool in tools]
            params["tool_choice"] = (
                {"type": "function", "name": tool_choice["function"]["name"]}
                if isinstance(tool_choice, dict)
                else tool_choice or "auto"
            )
        raw = await self._request(self._client.responses, params, ResponsesAccumulator)
        return self._parse(raw, model)


class OpenAIChatCompletionsProvider(OpenAIProvider):
    api_mode = "chat_completions"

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
        params = dict(
            model=model,
            messages=self._chat_messages(messages, model),
            max_completion_tokens=max_tokens,
        )
        if temperature is not None:
            params["temperature"] = temperature
        if reasoning_effort is not None:
            params["reasoning_effort"] = reasoning_effort
        if tools:
            params.update(tools=tools, tool_choice=tool_choice or "auto")
        raw = await self._request(self._client.chat.completions, params, ChatAccumulator)
        return self._parse(raw, model)
