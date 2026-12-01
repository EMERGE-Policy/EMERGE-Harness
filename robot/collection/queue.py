"""On-disk review queue shared by the driver (writer) and the agent reviewer.

Layout under ``<workspace>/.collection/``::

    collection.json            # written by the driver while collection is on
    pending/<clip_id>/         # clip.json + clip.npz, waiting for review
    reviewing/<clip_id>/       # claimed by a reviewer

Directories outside ``artifacts/`` survive workspace resets, so clips uploaded
just before a reset or shutdown are reviewed by the next reviewer that starts.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from robot.collection.paths import contained_path, validate_clip_metadata, validate_id
from robot.collection.segmenter import Clip

QUEUE_DIRNAME = ".collection"
MANIFEST_NAME = "collection.json"
CLIP_META = "clip.json"
CLIP_ARRAYS = "clip.npz"


def queue_root(workspace: Path) -> Path:
    return contained_path(workspace, QUEUE_DIRNAME)


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, prefix=f".{path.name}.",
                                     suffix=".tmp", encoding="utf-8", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
            stream.flush()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def write_manifest(workspace: Path, *, dataset_root: Path, rollout_id: str) -> None:
    """Register a driver's rollout/root binding in protected producer state."""
    validate_id(rollout_id)
    previous = read_manifest(workspace) or {}
    rollouts = dict(previous.get("rollouts") or {})
    rollouts[rollout_id] = str(Path(dataset_root).resolve())
    _atomic_json(contained_path(queue_root(workspace), MANIFEST_NAME), {
        "schema_version": "Emerge.collection.v1",
        "enabled": True,
        "dataset_root": str(Path(dataset_root).resolve()),
        "rollouts": rollouts,
    })


def read_manifest(workspace: Path) -> dict[str, Any] | None:
    path = contained_path(queue_root(workspace), MANIFEST_NAME)
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return None
    return manifest if isinstance(manifest, dict) and manifest.get("enabled") else None


def clip_dataset_root(workspace: Path, clip_dir: Path, meta: dict[str, Any]) -> Path:
    """Resolve output authority from producer state, never from the queued clip."""
    validate_clip_metadata(meta)
    if validate_id(clip_dir.name) != meta["clip_id"]:
        raise ValueError("Clip identifier does not match its queue directory")
    rollout_id = validate_id(meta.get("rollout_id"))
    manifest = read_manifest(workspace) or {}
    registered = manifest.get("rollouts", {}).get(rollout_id)
    if not isinstance(registered, str) or not Path(registered).is_absolute():
        raise ValueError("Clip rollout has not been registered by the driver")
    root = Path(registered).resolve()
    if Path(meta["dataset_root"]).resolve() != root:
        raise ValueError("Clip output root differs from its registered rollout")
    return root


def clear_manifest(workspace: Path) -> None:
    (queue_root(workspace) / MANIFEST_NAME).unlink(missing_ok=True)


def enqueue_clip(workspace: Path, clip: Clip, metadata: dict[str, Any]) -> Path:
    """Write one clip into ``pending/`` atomically and return its directory."""
    validate_id(clip.clip_id)
    pending = contained_path(queue_root(workspace), "pending")
    staging = contained_path(queue_root(workspace), "staging", clip.clip_id)
    staging.mkdir(parents=True, exist_ok=False)
    frames = clip.frames
    np.savez(
        staging / CLIP_ARRAYS,
        actions=np.stack([f.action for f in frames]).astype(np.float32),
        ee_pos=np.stack([f.ee_pos for f in frames]).astype(np.float32),
        ee_ori=np.stack([f.ee_ori for f in frames]).astype(np.float32),
        gripper_states=np.stack([f.gripper_states for f in frames]).astype(np.float32),
        agentview_rgb=np.stack([f.agentview_rgb for f in frames]).astype(np.uint8),
        eye_in_hand_rgb=np.stack([f.eye_in_hand_rgb for f in frames]).astype(np.uint8),
        review_rgb=np.stack([f.review_rgb for f in frames]).astype(np.uint8),
    )
    meta = {
        "schema_version": "Emerge.collection_clip.v1",
        "clip_id": clip.clip_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "skill": clip.skill,
        "semantic_skill": clip.semantic_skill,
        "instruction": clip.instruction,
        "vla_calls": len(clip.vla_call_steps),
        "vla_call_steps": clip.vla_call_steps,
        "vla_steps": clip.vla_steps,
        "prefix_frames": clip.prefix_frames,
        "total_frames": len(frames),
        "close_reason": clip.close_reason,
        "review_attempts": 0,
        **metadata,
    }
    _atomic_json(staging / CLIP_META, meta)
    pending.mkdir(parents=True, exist_ok=True)
    target = contained_path(pending, clip.clip_id)
    os.replace(staging, target)
    return target


def pending_clips(workspace: Path) -> list[Path]:
    pending = contained_path(queue_root(workspace), "pending")
    if not pending.is_dir():
        return []
    clips = [path for path in pending.iterdir() if not path.is_symlink() and (path / CLIP_META).is_file()]
    return sorted(clips, key=lambda path: path.stat().st_mtime_ns)


def claim_clip(workspace: Path, clip_dir: Path) -> Path | None:
    """Move a pending clip into ``reviewing/``; None if another reviewer won."""
    reviewing = contained_path(queue_root(workspace), "reviewing")
    reviewing.mkdir(parents=True, exist_ok=True)
    target = contained_path(reviewing, clip_dir.name)
    try:
        os.replace(clip_dir, target)
    except FileNotFoundError:
        return None
    return target


def release_clip(workspace: Path, clip_dir: Path, *, attempts: int | None = None) -> None:
    """Return a claimed clip to ``pending/`` (e.g. after a failed review)."""
    if attempts is not None:
        meta = read_clip_meta(clip_dir)
        meta["review_attempts"] = attempts
        _atomic_json(clip_dir / CLIP_META, meta)
    pending = contained_path(queue_root(workspace), "pending")
    pending.mkdir(parents=True, exist_ok=True)
    os.replace(clip_dir, contained_path(pending, clip_dir.name))


def quarantine_clip(workspace: Path, clip_dir: Path) -> None:
    """Stop retrying a rejected clip while retaining local evidence for diagnosis."""
    failed = contained_path(queue_root(workspace), "failed")
    failed.mkdir(parents=True, exist_ok=True)
    os.replace(clip_dir, contained_path(failed, clip_dir.name))


def recover_claimed(workspace: Path) -> int:
    """Return clips left in ``reviewing/`` by an interrupted reviewer."""
    reviewing = contained_path(queue_root(workspace), "reviewing")
    if not reviewing.is_dir():
        return 0
    count = 0
    for clip_dir in reviewing.iterdir():
        if not clip_dir.is_symlink() and (clip_dir / CLIP_META).is_file():
            release_clip(workspace, clip_dir)
            count += 1
    return count


def remove_clip(clip_dir: Path) -> None:
    shutil.rmtree(clip_dir, ignore_errors=True)


def read_clip_meta(clip_dir: Path) -> dict[str, Any]:
    meta = json.loads(contained_path(clip_dir, CLIP_META).read_text(encoding="utf-8"))
    if not isinstance(meta, dict):
        raise ValueError("Clip metadata must be an object")
    return meta


def load_clip_arrays(clip_dir: Path) -> dict[str, np.ndarray]:
    with np.load(contained_path(clip_dir, CLIP_ARRAYS)) as data:
        return {key: data[key] for key in data.files}
