"""Encode images sent to the model.

Every image goes into the request as a base64 data URL and is re-sent with the
conversation history on every later turn. Lossless PNG camera frames are
several times larger than JPEG, and through the API gateway the upload and
decode of that payload dominated request latency (5 camera views: ~40 s as PNG,
~8 s as JPEG, identical token count and answer). Images on disk, perception
service inputs and collected training data are unaffected.
"""

from __future__ import annotations

import base64
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

JPEG_QUALITY = 90


def to_jpeg_bytes(source: Any, *, quality: int = JPEG_QUALITY) -> bytes:
    """Return JPEG bytes for a path, encoded image bytes, PIL image or RGB array."""
    if isinstance(source, (str, Path)):
        with Image.open(source) as opened:
            image = opened.copy()
    elif isinstance(source, (bytes, bytearray)):
        with Image.open(BytesIO(source)) as opened:
            image = opened.copy()
    elif isinstance(source, np.ndarray):
        image = Image.fromarray(np.asarray(source, dtype=np.uint8))
    else:
        image = source
    if image.mode in {"RGBA", "LA"} or "transparency" in image.info:
        rgba = image.convert("RGBA")
        image = Image.new("RGB", rgba.size, "white")
        image.paste(rgba, mask=rgba.getchannel("A"))
    elif image.mode != "RGB":
        image = image.convert("RGB")
    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=quality)
    return buffer.getvalue()


def jpeg_data_url(source: Any, *, quality: int = JPEG_QUALITY) -> str:
    encoded = base64.b64encode(to_jpeg_bytes(source, quality=quality)).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"
