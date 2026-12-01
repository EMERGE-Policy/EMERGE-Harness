"""Request-local stream state and lossless accumulation for the three protocols."""

from __future__ import annotations

import json
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass
from typing import Awaitable, Callable


@dataclass
class TextSink:
    callback: Callable[[str], Awaitable[None]]
    delivered: bool = False

    async def send(self, text: str):
        if text:
            self.delivered = True
            await self.callback(text)


@dataclass
class AttemptState:
    # Includes reasoning and tool events, even when no UI callback is attached.
    started: bool = False


text_sink: ContextVar[TextSink | None] = ContextVar("emerge_text_sink", default=None)
attempt_state: ContextVar[AttemptState | None] = ContextVar("emerge_attempt", default=None)


async def iter_sse(response):
    """Read SSE across arbitrary HTTP chunk boundaries, including multiline data."""
    data = []
    async for line in response.iter_lines():
        if line == "":
            if data:
                payload = "\n".join(data)
                data = []
                if payload.strip() == "[DONE]":
                    return
                event = json.loads(payload)
                if not isinstance(event, dict):
                    raise ValueError("SSE model event must be an object")
                yield event
        elif line.startswith("data:"):
            data.append(line[5:].removeprefix(" "))
    if data:
        payload = "\n".join(data)
        if payload.strip() != "[DONE]":
            event = json.loads(payload)
            if not isinstance(event, dict):
                raise ValueError("SSE model event must be an object")
            yield event


class ResponsesAccumulator:
    def __init__(self):
        self.final = None
        self.items = {}

    @staticmethod
    def validate_complete(raw):
        if (
            not isinstance(raw, dict)
            or raw.get("status") not in {"completed", "incomplete"}
            or not isinstance(raw.get("output"), list)
        ):
            raise ValueError("Responses API returned no completed/incomplete response")

    def feed(self, event):
        kind = event.get("type", "")
        if kind == "response.failed":
            from Emerge.providers.base import ProviderResponseError

            raise ProviderResponseError(
                event.get("response", {}).get("error") or {"message": "Responses request failed"}
            )
        if kind == "response.output_item.done":
            self.items[event["output_index"]] = deepcopy(event["item"])
        if kind in {"response.completed", "response.incomplete"}:
            self.final = deepcopy(event["response"])
        delta = (
            event.get("delta", "")
            if kind in {"response.output_text.delta", "response.refusal.delta"}
            else ""
        )
        meaningful = kind.startswith(
            (
                "response.output_",
                "response.reasoning_",
                "response.function_call_",
                "response.refusal",
            )
        )
        return delta, meaningful

    def finish(self):
        if self.final is None:
            raise ValueError("Responses stream ended without a final response")
        # Completed item events contain the final encrypted_content, unlike item.added.
        output = self.final.get("output", [])
        for index, item in sorted(self.items.items()):
            if index < len(output):
                # The terminal response is authoritative; some gateways attach
                # encrypted state there only, others on output_item.done.
                output[index] = {**item, **output[index]}
                if not output[index].get("encrypted_content") and item.get("encrypted_content"):
                    output[index]["encrypted_content"] = item["encrypted_content"]
            elif index == len(output):
                output.append(item)
            else:
                raise ValueError("Responses stream has missing output items")
        self.final["output"] = output
        self.validate_complete(self.final)
        return self.final


class ChatAccumulator:
    def __init__(self):
        self.message = {"role": "assistant", "content": ""}
        self.calls = {}
        self.finish_reason = None
        self.usage = {}

    @staticmethod
    def validate_complete(raw):
        if not isinstance(raw, dict) or not raw.get("choices"):
            raise ValueError("Chat Completions API returned no choices")
        choice = raw["choices"][0]
        if not isinstance(choice.get("message"), dict) or not choice.get("finish_reason"):
            raise ValueError("Chat Completions response has no complete message/finish reason")

    def feed(self, event):
        if event.get("usage"):
            self.usage = deepcopy(event["usage"])
        text, meaningful = "", False
        for choice in event.get("choices", []):
            if choice.get("index", 0) != 0:
                raise ValueError("Only one completion choice is supported")
            delta = choice.get("delta") or {}
            meaningful = meaningful or bool(delta)
            self.finish_reason = choice.get("finish_reason") or self.finish_reason
            for key in ("content", "refusal", "reasoning_content"):
                if delta.get(key):
                    self.message[key] = self.message.get(key, "") + delta[key]
                    if key in {"content", "refusal"}:
                        text += delta[key]
            for call in delta.get("tool_calls") or []:
                accumulated = self.calls.setdefault(
                    call["index"],
                    {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
                )
                if call.get("id"):
                    accumulated["id"] = call["id"]
                for key in ("name", "arguments"):
                    accumulated["function"][key] += (call.get("function") or {}).get(key) or ""
        return text, meaningful

    def finish(self):
        if self.finish_reason is None:
            raise ValueError("Chat Completions stream ended without a finish reason")
        if self.calls:
            self.message["tool_calls"] = [call for _, call in sorted(self.calls.items())]
        self.message["content"] = self.message["content"] or None
        return {
            "choices": [{"message": self.message, "finish_reason": self.finish_reason}],
            "usage": self.usage,
        }


class MessagesAccumulator:
    def __init__(self):
        self.message = None
        self.blocks = {}
        self.arguments = {}
        self.closed_blocks = set()
        self.stopped = False

    @staticmethod
    def validate_complete(raw):
        if (
            not isinstance(raw, dict)
            or raw.get("type") != "message"
            or not raw.get("stop_reason")
            or not isinstance(raw.get("content"), list)
        ):
            raise ValueError("Claude returned no complete message/stop reason")

    def feed(self, event):
        kind = event.get("type")
        if kind == "message_start":
            self.message = deepcopy(event["message"])
        elif kind == "content_block_start":
            self.blocks[event["index"]] = deepcopy(event["content_block"])
        elif kind == "content_block_delta":
            index, delta = event["index"], event["delta"]
            block = self.blocks[index]
            if delta["type"] == "input_json_delta":
                self.arguments[index] = self.arguments.get(index, "") + delta["partial_json"]
            elif delta["type"] in {"text_delta", "thinking_delta", "signature_delta"}:
                key = delta["type"].removesuffix("_delta")
                block[key] = block.get(key, "") + delta[key]
            elif delta["type"] == "citations_delta":
                block.setdefault("citations", []).append(deepcopy(delta["citation"]))
            else:
                raise ValueError(f"Unsupported Claude content delta: {delta['type']}")
            return delta.get("text", ""), True
        elif kind == "content_block_stop":
            index = event["index"]
            if index in self.arguments:
                self.blocks[index]["input"] = json.loads(self.arguments[index])
            self.closed_blocks.add(index)
        elif kind == "message_delta":
            if self.message is None:
                raise ValueError("Claude stream missing message_start")
            self.message.update(deepcopy(event.get("delta") or {}))
            self.message.setdefault("usage", {}).update(event.get("usage") or {})
        elif kind == "message_stop":
            self.stopped = True
        return "", kind == "content_block_start"

    def finish(self):
        if not self.stopped or self.message is None or set(self.blocks) != self.closed_blocks:
            raise ValueError("Claude stream ended before message/content blocks completed")
        self.message["content"] = [block for _, block in sorted(self.blocks.items())]
        self.validate_complete(self.message)
        return self.message
