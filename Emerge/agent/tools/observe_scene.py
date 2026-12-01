"""Discover the current workspace camera images using the sub-agent protocol."""

import asyncio
import json
from pathlib import Path
from typing import Any

from Emerge.agent.tools.image import ViewImageTool
from Emerge.base import Tool


class ObserveSceneTool(Tool):
    """Load current camera paths from observation.json and return their pixels."""

    def __init__(self, workspace: Path, allowed_dir: Path | None = None) -> None:
        self._images = ViewImageTool(workspace=workspace, allowed_dir=allowed_dir)

    @property
    def name(self) -> str:
        return "observe_scene"

    @property
    def description(self) -> str:
        return (
            "View all current robot camera images. Automatically read "
            "artifacts/observations/observation.json and load every views[].image_path; "
            "no image paths are needed. Add the actual images to your context and "
            "save their originals in image memory with camera and revision metadata. "
            "Call again after the scene changes to obtain fresh evidence. "
            "Use view_image for a specific uploaded image or a stored historical image."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {"type": "object", "properties": {}}

    async def execute(self, **kwargs: Any) -> str | list[dict[str, Any]]:
        try:
            return await asyncio.to_thread(self._load_scene)
        except PermissionError as exc:
            return f"Error: {exc}"
        except FileNotFoundError:
            return (
                "Error: Current observation manifest is unavailable at "
                "artifacts/observations/observation.json. Check that the controller "
                "publishes observations to this workspace. For other uploaded images, "
                "use list_dir to find the file and view_image to inspect it."
            )
        except Exception as exc:
            return f"Error observing scene: {exc}"

    def _load_scene(self) -> list[dict[str, Any]]:
        manifest_path = self._images._resolve("artifacts/observations/observation.json")
        # Follow task_verification's read/recheck protocol. Freeze bytes before
        # preparing images so later camera overwrites cannot change this result.
        for _ in range(3):
            manifest = manifest_path.read_text(encoding="utf-8")
            payload = json.loads(manifest)
            views = payload.get("views")
            if not isinstance(views, list) or not views:
                raise ValueError("Observation must contain a non-empty views list")
            names = [view["name"] for view in views]
            if any(not isinstance(name, str) or not name.strip() for name in names):
                raise ValueError("Each observation camera must have a non-empty name")
            if len(set(names)) != len(names):
                raise ValueError("Observation camera names must be unique")
            reference_view = payload["reference_view"]
            if reference_view not in names:
                raise ValueError("Observation reference_view must name an available camera")
            snapshots = [
                (view["name"], *self._images._read_image(view["image_path"]))
                for view in views
            ]
            if manifest_path.read_text(encoding="utf-8") == manifest:
                break
        else:
            raise RuntimeError("Observation changed while reading camera images; retry observe_scene")

        revision = payload.get("revision")
        content = [{
            "type": "text",
            "text": json.dumps({
                "observation": "CURRENT",
                "revision": revision,
                "reference_view": reference_view,
                "views": names,
            }, ensure_ascii=False),
        }]
        for name, image_path, raw in snapshots:
            content.append({
                "type": "text", "text": f"CURRENT revision={revision} camera={name}",
            })
            content.extend(self._images._image_content(
                image_path, raw, "high",
                observation={
                    "camera": name, "revision": revision, "reference_view": reference_view,
                },
            ))
        return content
