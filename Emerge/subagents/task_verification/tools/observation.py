"""Freeze current images and retain one previous snapshot per workspace store."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from Emerge.utils.model_images import jpeg_data_url


@dataclass(frozen=True, slots=True)
class CameraView:
    name: str
    image_path: Path
    image_bytes: bytes | None = None
    geometry: str = ""

    def image_data_url(self) -> str:
        raw = self.image_bytes if self.image_bytes is not None else self.image_path.read_bytes()
        return jpeg_data_url(raw)


@dataclass(frozen=True, slots=True)
class CameraObservation:
    reference_view: str
    views: tuple[CameraView, ...]
    revision: int | None = None


class ObservationStore:
    """Keep immutable snapshots; history never crosses workspace instances."""

    def __init__(self, workspace: str | Path) -> None:
        self.workspace = Path(workspace).expanduser().resolve()
        self.manifest_path = (
            self.workspace / "artifacts/observations/observation.json"
        )
        self._current: CameraObservation | None = None
        self._latest: CameraObservation | None = None
        self._previous: CameraObservation | None = None

    def reset(self) -> None:
        # A new verification run gets fresh images, but can compare the last run.
        self._current = None

    @property
    def previous(self) -> CameraObservation | None:
        return self._previous

    def load(self) -> CameraObservation:
        if self._current is not None:
            return self._current
        # Camera paths are overwritten by the driver. Read bytes now, never
        # re-read a historical path when presenting a previous observation.
        for _ in range(3):
            manifest = self.manifest_path.read_text(encoding="utf-8")
            payload = json.loads(manifest)
            views = tuple(
                CameraView(
                    name=str(item["name"]),
                    image_path=self.workspace / item["image_path"],
                    image_bytes=(self.workspace / item["image_path"]).read_bytes(),
                    geometry=json.dumps(
                        {key: item.get(key) for key in
                         ("width", "height", "intrinsics", "T_world_camera")},
                        sort_keys=True,
                    ),
                )
                for item in payload["views"]
            )
            if self.manifest_path.read_text(encoding="utf-8") == manifest:
                break
        else:
            raise RuntimeError("Observation changed while reading verification images; retry observation")
        revision = payload.get("revision")
        if not isinstance(revision, int) or isinstance(revision, bool):
            revision = None
        if revision is None or (
            self._latest is not None
            and (self._latest.revision is None or revision < self._latest.revision)
        ):
            # No trustworthy ordering, or simulation reset: discard history.
            self._previous = None
            self._latest = None
        if self._latest is not None and revision == self._latest.revision:
            self._current = self._latest
            return self._current
        self._current = CameraObservation(
            reference_view=str(payload["reference_view"]),
            views=views,
            revision=revision,
        )
        self._previous = self._latest
        self._latest = self._current
        return self._current
