"""Multi-camera observation tool for visual task verification."""

from __future__ import annotations

import json
from typing import Any

from Emerge.base import Tool
from Emerge.subagents import ImageContent, SubagentToolResult, TextContent
from Emerge.subagents.task_verification.tools.observation import (
    ObservationStore,
)


class ObserveSceneTool(Tool):
    def __init__(self, store: ObservationStore) -> None:
        self._store = store

    @property
    def name(self) -> str:
        return "observe_scene"

    @property
    def description(self) -> str:
        return (
            "Load every current camera view for visual task verification. "
            "Set compare_previous=true when checking insertion progress or stalling; "
            "include the previous verification snapshot when available. "
            "Call this before judging any requested object state or relation."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "compare_previous": {
                    "type": "boolean",
                    "default": False,
                    "description": "Compare against the previous distinct verification snapshot for progress checks",
                },
            },
        }

    async def execute(self, compare_previous: bool = False) -> SubagentToolResult:
        observation = self._store.load()
        content = []
        previous = self._store.previous if compare_previous else None
        current_views = {view.name: view for view in observation.views}
        comparable = tuple(
            view for view in previous.views
            if view.name in current_views and view.geometry == current_views[view.name].geometry
        ) if previous else ()
        if compare_previous:
            content.append(TextContent(
                "Historical images are for progress comparison only. Current grasp and goal "
                "must be judged from CURRENT images. Compare the same target and entrance; "
                "do not infer no progress from missing history, occlusion, or repeated use "
                "of the same revision pair."
            ))
            if not comparable:
                content.append(TextContent(
                    "No previous distinct snapshot with matching camera geometry is available; "
                    "temporal progress is uncertain."
                ))
            for view in comparable:
                content.extend((
                    TextContent(f"PREVIOUS revision={previous.revision} camera={view.name}"),
                    ImageContent(view.image_data_url(), detail="high"),
                ))
        for view in observation.views:
            content.extend(
                (
                    TextContent(f"CURRENT revision={observation.revision} camera={view.name}"),
                    ImageContent(view.image_data_url(), detail="high"),
                )
            )
        summary = {
            "reference_view": observation.reference_view,
            "views": [view.name for view in observation.views],
            "revision": observation.revision,
            "comparison_requested": compare_previous,
            "previous_revision": previous.revision if comparable else None,
            "comparison_views": [view.name for view in comparable],
        }
        return SubagentToolResult(
            text=json.dumps(summary, ensure_ascii=False),
            content=tuple(content),
        )
