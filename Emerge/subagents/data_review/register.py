"""Assemble the Data Review Subagent and build its per-clip tasks."""

from __future__ import annotations

from typing import Any

import numpy as np

from Emerge.base import ToolRegistry
from Emerge.providers.base import LLMProvider
from Emerge.subagents.content import ImageContent, TextContent
from Emerge.subagents.data_review.agent import (
    DATA_REVIEW_SYSTEM_PROMPT,
    DataReviewSubagent,
    SubmitDataReviewTool,
)
from Emerge.subagents.models import SubagentTask
from Emerge.utils.model_images import jpeg_data_url


def build_data_review_subagent(
    provider: LLMProvider,
    *,
    model: str | None = None,
    max_iterations: int = 2,
) -> DataReviewSubagent:
    submission_tool = SubmitDataReviewTool()
    tools = ToolRegistry()
    tools.register(submission_tool)
    return DataReviewSubagent(
        name="data_review",
        description="Keep or discard one recorded VLA phase clip for fine-tuning data.",
        system_prompt=DATA_REVIEW_SYSTEM_PROMPT,
        provider=provider,
        tools=tools,
        capabilities=("data_review",),
        input_modalities=("text", "image"),
        model=model,
        max_iterations=max_iterations,
        submission_tool=submission_tool,
    )


def sample_frame_indices(total: int, prefix: int, count: int) -> list[int]:
    """Evenly spaced frames over the VLA part, plus the clip's first frame and
    the last prefix frame. The first and last clip frames are always included."""
    count = max(2, count)
    start = min(prefix, total - 1)
    indices = {int(round(value)) for value in np.linspace(start, total - 1, count)}
    indices.add(0)
    if prefix > 0:
        indices.add(prefix - 1)
    return sorted(indices)


def _frame_label(index: int, meta: dict[str, Any]) -> str:
    prefix = int(meta["prefix_frames"])
    if index < prefix:
        return f"frame {index} (approach before the first VLA call)"
    offset = index - prefix
    for call, steps in enumerate(meta["vla_call_steps"], start=1):
        if offset < steps:
            return f"frame {index} (VLA call {call}, step {offset + 1}/{steps})"
        offset -= steps
    return f"frame {index} (VLA phase)"


def _image_data_url(image: np.ndarray) -> str:
    # Raw LIBERO renders are upside down; show them upright.
    upright = np.ascontiguousarray(np.asarray(image, dtype=np.uint8)[::-1, ::-1])
    return jpeg_data_url(upright)


def build_review_task(
    meta: dict[str, Any],
    arrays: dict[str, np.ndarray],
    *,
    sample_frames: int,
    timeout: float | None,
) -> SubagentTask:
    total = int(meta["total_frames"])
    indices = sample_frame_indices(total, int(meta["prefix_frames"]), sample_frames)
    calls = ", ".join(str(steps) for steps in meta["vla_call_steps"])
    summary = (
        "Review this recorded VLA phase clip.\n"
        f"Skill: {meta['skill']}\n"
        f"Local instruction: {meta['instruction']}\n"
        f"Full task (context only): {meta.get('source_task') or '(unknown)'}\n"
        f"Completion criterion: {meta.get('completion') or '(not provided)'}\n"
        f"VLA calls: {meta['vla_calls']} (steps per call: {calls}; total {meta['vla_steps']})\n"
        f"Approach frames before the first VLA call: {meta['prefix_frames']}\n"
        f"Clip frames: {total} at 20 Hz; phase closed by: {meta['close_reason']}\n"
        "Third-person frames follow in time order, then the final wrist-camera frame."
    )
    content: list[TextContent | ImageContent] = [TextContent(summary)]
    for index in indices:
        content.append(TextContent(_frame_label(index, meta)))
        content.append(ImageContent(_image_data_url(arrays["review_rgb"][index]), detail="high"))
    content.append(TextContent(f"wrist camera, frame {total - 1} (last)"))
    content.append(ImageContent(_image_data_url(arrays["eye_in_hand_rgb"][total - 1]), detail="low"))
    return SubagentTask(content=tuple(content), timeout=timeout)
