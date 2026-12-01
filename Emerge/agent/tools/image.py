"""Load a local image into the main agent's model context."""

import asyncio
import base64
from io import BytesIO
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

from Emerge.agent.memory import MemoryStore
from Emerge.agent.tools.filesystem import _FsTool
from Emerge.utils.model_images import to_jpeg_bytes


class ViewImageTool(_FsTool):
    """Return canonical text/image blocks containing an immutable image snapshot."""

    _MAX_FILE_BYTES = 20 * 1024 * 1024
    _MAX_IMAGE_BYTES = 5 * 1024 * 1024
    _MAX_DIMENSION = 2048
    _FORMATS = {"PNG", "JPEG", "WEBP", "GIF"}

    @property
    def name(self) -> str:
        return "view_image"

    @property
    def description(self) -> str:
        return (
            "View a local PNG, JPEG, WebP, or static GIF image by adding its pixels "
            "to your context and saving its original bytes in memory/images/. "
            "Paths are relative to the workspace unless absolute. "
            "Use observe_scene to load all current robot cameras automatically. "
            "For past images, read memory/images/index.jsonl and view a stored path. "
            "Images are snapshots; call again after the scene changes. "
            "Large images are resized to at most 2048 pixels on the longest side."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "minLength": 1,
                    "description": "Local image path, absolute or relative to the workspace",
                },
                "detail": {
                    "type": "string",
                    "enum": ["auto", "low", "high"],
                    "default": "auto",
                    "description": "Image detail hint for models that support it",
                },
            },
            "required": ["path"],
        }

    async def execute(
        self, path: str, detail: str = "auto", **kwargs: Any
    ) -> str | list[dict[str, Any]]:
        try:
            return await asyncio.to_thread(self._load_image, path, detail)
        except PermissionError as exc:
            return f"Error: {exc}"
        except Exception as exc:
            return f"Error viewing image: {exc}"

    def _load_image(self, path: str, detail: str) -> list[dict[str, Any]]:
        fp, raw = self._read_image(path)
        return self._image_content(fp, raw, detail)

    def _read_image(self, path: str) -> tuple[Path, bytes]:
        """Resolve and freeze a file before preparing model input or saving memory."""
        fp = self._resolve(path)
        if not fp.is_file():
            raise ValueError(f"Image file not found or not a regular file: {path}")
        with fp.open("rb") as stream:
            raw = stream.read(self._MAX_FILE_BYTES + 1)
        if len(raw) > self._MAX_FILE_BYTES:
            raise ValueError("Image file exceeds the 20 MiB limit")
        return fp, raw

    def _image_content(
        self, fp: Path, raw: bytes, detail: str,
        *, observation: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        if detail not in {"auto", "low", "high"}:
            raise ValueError("detail must be auto, low, or high")

        with Image.open(BytesIO(raw)) as source:
            if source.format not in self._FORMATS:
                raise ValueError("Supported formats: PNG, JPEG, WebP, static GIF")
            image_format = source.format
            source_size = source.size
            if getattr(source, "is_animated", False):
                raise ValueError("Animated images are unsupported; extract a still frame first")
            image = ImageOps.exif_transpose(source)
            original_size = image.size
            transparent = "A" in image.getbands() or "transparency" in image.info
            image = image.convert("RGBA" if transparent else "RGB")
            image.thumbnail(
                (self._MAX_DIMENSION, self._MAX_DIMENSION), Image.Resampling.LANCZOS
            )

        # Normalize from decoded pixels rather than trusting the filename suffix.
        # JPEG keeps the request small; see Emerge.utils.model_images.
        payload = to_jpeg_bytes(image)
        mime = "image/jpeg"
        if len(payload) > self._MAX_IMAGE_BYTES:
            raise ValueError("Encoded image exceeds the 5 MiB limit")

        # Keep the original file, including full resolution, independently of
        # model input resizing and later camera-file overwrites.
        workspace = (self._workspace or self._allowed_dir or fp.parent).expanduser().resolve()
        self._resolve(str(workspace / "memory/images"))
        reference = MemoryStore(workspace).remember_image(
            raw, image_format=image_format, source=fp, size=source_size,
            observation=observation,
        )
        encoded = base64.b64encode(payload).decode("ascii")
        return [
            {
                "type": "text",
                "text": (
                    f"Image memory: {reference}\nSource: {fp}\n"
                    f"Original dimensions: {original_size[0]}x{original_size[1]}; "
                    f"supplied dimensions: {image.width}x{image.height}.\n"
                    "This image reflects the file at tool-call time."
                ),
            },
            {
                "type": "image_url",
                "image_url": {"url": f"data:{mime};base64,{encoded}", "detail": detail},
            },
        ]
