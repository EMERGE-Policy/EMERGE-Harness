"""Data Review Subagent: keep or discard one recorded VLA phase clip."""

from __future__ import annotations

import json
from typing import Any

from Emerge.base import Tool
from Emerge.subagents.base import BaseSubagent
from Emerge.subagents.context import SubagentRunContext
from Emerge.subagents.models import SubagentResult, SubagentTask

DATA_REVIEW_SYSTEM_PROMPT = """
You review one recorded VLA phase clip for an imitation-learning dataset. The
clip shows a robot executing one local skill (for example pick or place).

Judge qualitatively from the sampled frames and the clip metadata, then call
`submit_data_review` exactly once:
- keep: the skill visibly reached its completion criterion with a clean,
  continuous motion, without failed attempts, restarts, or disturbing other
  objects.
- discard: the skill did not complete, completion is uncertain, the calls
  reflect a miss followed by retries, the motion is hesitant or wandering, the
  wrong object was handled, or other objects were knocked over or displaced.

A phase may span several consecutive VLA calls of the same skill, for example
40 steps and then 30 more. When the later call simply continues progress that
was already being made and the result is good, keep it like a single call.
Calls where an earlier one failed and a later one starts over are retries.
Frames before the first VLA frame are the end of the preceding approach.
When the evidence is unclear, discard.

After submitting, reply with at most one short sentence.
""".strip()


class SubmitDataReviewTool(Tool):
    """Store the final keep/discard decision for one clip."""

    def __init__(self) -> None:
        self.last_result: dict[str, Any] | None = None

    @property
    def name(self) -> str:
        return "submit_data_review"

    @property
    def description(self) -> str:
        return "Submit the final keep or discard decision for the reviewed clip."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "decision": {
                    "type": "string",
                    "enum": ["keep", "discard"],
                    "description": "keep only clean, efficient, completed executions",
                },
                "reason": {
                    "type": "string",
                    "description": "One or two sentences of visible evidence",
                    "minLength": 1,
                },
            },
            "required": ["decision", "reason"],
        }

    def reset(self) -> None:
        self.last_result = None

    async def execute(self, decision: str, reason: str) -> str:
        if decision not in {"keep", "discard"}:
            raise ValueError("decision must be keep or discard")
        self.last_result = {"decision": decision, "reason": reason.strip()}
        return json.dumps(self.last_result, ensure_ascii=False)


class DataReviewSubagent(BaseSubagent):
    def __init__(self, *, submission_tool: SubmitDataReviewTool, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._submission_tool = submission_tool

    async def _run(self, task: SubagentTask) -> SubagentResult:
        self._submission_tool.reset()
        return await super()._run(task)

    def _tool_work_complete(self) -> bool:
        return self._submission_tool.last_result is not None

    def build_result(
        self,
        *,
        task: SubagentTask,
        content: str | None,
        context: SubagentRunContext,
        metadata: dict[str, Any],
    ) -> SubagentResult:
        review = self._submission_tool.last_result
        if review is None:
            return SubagentResult.failure(
                task, self.name, "No data review was submitted.", metadata=metadata
            )
        return SubagentResult.success(
            task, self.name, f"Data review: {review['decision']}.",
            output=review, metadata=metadata,
        )
