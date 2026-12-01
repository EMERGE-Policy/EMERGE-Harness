"""Store reviewed clips; kept clips use the input format of
``training/vla/scripts/convert_libero_hdf5.py``.

Layout under the dataset root::

    clips/<suite>/<name>/          # one folder per kept clip, <name> = <task>__<skill>__<id8>
        demo.hdf5                  # data/demo_0
        demo_0.json                # annotation: one segment covering the clip
        clip.json                  # clip metadata and review decision
        preview.mp4                # agentview | wrist, upright; not used for training
    held/<rollout_id>/<name>/      # kept clips of a rollout whose task has not succeeded yet
    discarded/<clip_id>.json       # metadata and review decision of discarded clips
    .rollouts/<rollout_id>.json    # rollout outcome: running, success or failed
    train/hdf5/<suite>/<name>_demo.hdf5 -> clips/<suite>/<name>/demo.hdf5
    train/annotations/<suite>/<name>    -> clips/<suite>/<name>

``train/`` holds only relative symlinks arranged as the converter expects::

    convert_libero_hdf5.py --hdf5-root <root>/train/hdf5 --annotations-dir <root>/train/annotations

Only clips from rollouts whose whole task succeeded are used. A kept clip of a
rollout that has not succeeded yet waits in ``held/``; it moves to ``clips/``
when the environment reports success and is deleted when the rollout ends
without success. A rollout killed before cleanup leaves its clips in ``held/``,
outside the training view.

Copy the root with symlinks preserved (``cp -a`` / ``rsync -a``).
"""

from __future__ import annotations

import fcntl
import json
import os
import shutil
import subprocess
import tempfile
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
from loguru import logger

from robot.collection.paths import contained_path, validate_clip_metadata, validate_id

TRAINING_IMAGE_SIZE = 128
PREVIEW_SCALE = 2


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, prefix=f".{path.name}.",
                                     suffix=".tmp", encoding="utf-8", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


@contextmanager
def _writer_lock(root: Path):
    root.mkdir(parents=True, exist_ok=True)
    with contained_path(root, ".write.lock").open("a+b") as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        yield


def clip_folder_name(meta: dict[str, Any]) -> str:
    validate_clip_metadata(meta)
    return f"{meta['task']}__{meta['skill']}__{meta['clip_id'][:8]}"


def build_annotation(meta: dict[str, Any], total_frames: int) -> dict[str, Any]:
    return {
        "annotation_status": "approved",
        "frame_index_base": 0,
        "interval_convention": "closed",
        "fps": 20,
        "total_frames": total_frames,
        "source_task": meta["source_task"],
        "segments": [{
            "start_frame": 0,
            "end_frame": total_frames - 1,
            "skill": meta["skill"],
            "task": meta["instruction"],
        }],
        "unlabelled_intervals": [],
    }


def validate_arrays(arrays: dict[str, np.ndarray]) -> int:
    n = int(arrays["actions"].shape[0])
    expected = {
        "actions": (n, 7),
        "ee_pos": (n, 3),
        "ee_ori": (n, 3),
        "gripper_states": (n, 2),
        "agentview_rgb": (n, TRAINING_IMAGE_SIZE, TRAINING_IMAGE_SIZE, 3),
        "eye_in_hand_rgb": (n, TRAINING_IMAGE_SIZE, TRAINING_IMAGE_SIZE, 3),
    }
    if n < 1:
        raise ValueError("clip has no frames")
    for key, shape in expected.items():
        if tuple(arrays[key].shape) != shape:
            raise ValueError(f"{key}: expected {shape}, got {tuple(arrays[key].shape)}")
    for key in ("agentview_rgb", "eye_in_hand_rgb"):
        if arrays[key].dtype != np.uint8:
            raise ValueError(f"{key} must be uint8")
    for key in ("actions", "ee_pos", "ee_ori", "gripper_states"):
        if not np.isfinite(arrays[key]).all():
            raise ValueError(f"{key} contains non-finite values")
    return n


def _write_demo_hdf5(path: Path, meta: dict[str, Any], arrays: dict[str, np.ndarray], n: int) -> None:
    import h5py

    with h5py.File(path, "w") as handle:
        group = handle.create_group("data").create_group("demo_0")
        group.attrs["num_samples"] = n
        group.attrs["clip_id"] = meta["clip_id"]
        group.create_dataset("actions", data=arrays["actions"].astype(np.float32))
        obs = group.create_group("obs")
        for key in ("ee_pos", "ee_ori", "gripper_states"):
            obs.create_dataset(key, data=arrays[key].astype(np.float32))
        for key in ("agentview_rgb", "eye_in_hand_rgb"):
            obs.create_dataset(key, data=arrays[key].astype(np.uint8))


def write_preview(path: Path, meta: dict[str, Any], arrays: dict[str, np.ndarray]) -> None:
    """Side-by-side agentview | wrist video, upright, with the frame role labelled."""
    import cv2

    size = TRAINING_IMAGE_SIZE * PREVIEW_SCALE
    raw = path.with_name(f".{path.stem}.mp4v.mp4")
    writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (2 * size, size))
    prefix = int(meta["prefix_frames"])
    try:
        for index in range(int(arrays["actions"].shape[0])):
            views = [
                cv2.resize(np.ascontiguousarray(arrays[key][index][::-1, ::-1]), (size, size),
                           interpolation=cv2.INTER_NEAREST)
                for key in ("agentview_rgb", "eye_in_hand_rgb")
            ]
            frame = cv2.cvtColor(np.concatenate(views, axis=1), cv2.COLOR_RGB2BGR)
            role = "attach prefix" if index < prefix else "VLA"
            label = f"{meta['skill']} {index}/{arrays['actions'].shape[0] - 1} {role}"
            cv2.putText(frame, label, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
            writer.write(frame)
    finally:
        writer.release()
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is not None:
        # OpenCV's mp4v does not play in browsers/VSCode; re-encode to H.264.
        result = subprocess.run(
            [ffmpeg, "-y", "-loglevel", "error", "-i", str(raw), "-c:v", "libx264",
             "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)],
            capture_output=True, text=True,
        )
        if result.returncode == 0:
            raw.unlink(missing_ok=True)
            return
        logger.warning("Preview H.264 encoding failed: {}", result.stderr.strip()[:200])
    os.replace(raw, path)


def _link(link: Path, target: Path) -> None:
    """Replace a training link atomically so retries never expose a missing link."""
    link.parent.mkdir(parents=True, exist_ok=True)
    temporary = link.with_name(f".{link.name}.{uuid4().hex}.tmp")
    try:
        temporary.symlink_to(os.path.relpath(target, link.parent))
        os.replace(temporary, link)
    finally:
        temporary.unlink(missing_ok=True)


def write_kept_clip(
    dataset_root: Path,
    meta: dict[str, Any],
    arrays: dict[str, np.ndarray],
    review: dict[str, Any],
) -> dict[str, Any]:
    """Write one kept clip folder and link it into the training view."""
    root = Path(dataset_root).resolve()
    n = validate_arrays(arrays)
    name = clip_folder_name(meta)
    rollout_id = meta.get("rollout_id")
    with _writer_lock(root):
        discarded = contained_path(root, "discarded", f"{meta['clip_id']}.json")
        if discarded.is_file():
            return json.loads(discarded.read_text(encoding="utf-8"))
        state = rollout_state(root, rollout_id) if rollout_id else "success"
        if state == "failed":
            return _discard(root, meta, review, "task_failed")
        held = state != "success"
        # Even an already-successful rollout goes through held storage so a
        # crash before publication leaves a discoverable, complete source.
        folder = contained_path(root, "held", rollout_id or "standalone", name)
        staging = contained_path(root, "held", rollout_id or "standalone", f".{name}.tmp")
        shutil.rmtree(staging, ignore_errors=True)
        staging.mkdir(parents=True)
        _write_demo_hdf5(staging / "demo.hdf5", meta, arrays, n)
        _atomic_json(staging / "demo_0.json", build_annotation(meta, n))
        record = _record(meta, review, demo=None)
        record["held_until_task_success"] = True
        _atomic_json(staging / "clip.json", record)
        try:
            write_preview(staging / "preview.mp4", meta, arrays)
        except Exception:
            logger.exception("Could not write the preview for clip {}", meta["clip_id"])
        shutil.rmtree(folder, ignore_errors=True)
        os.replace(staging, folder)
        if not held:
            _publish_clip(root, record)
    return record


def _link_training_view(root: Path, suite: str, name: str, folder: Path) -> None:
    _link(contained_path(root, "train", "hdf5", suite, f"{name}_demo.hdf5"), contained_path(folder, "demo.hdf5"))
    # The converter discovers annotations first: publish this entry last.
    _link(contained_path(root, "train", "annotations", suite, name), folder)


def _publish_clip(root: Path, record: dict[str, Any]) -> None:
    """Journal publication before moving data; replay also repairs already-moved clips."""
    name = clip_folder_name(record)
    if contained_path(root, "discarded", f"{record['clip_id']}.json").is_file():
        _remove_discarded_artifacts(root, record)
        return
    rollout_id = record.get("rollout_id")
    if rollout_id and rollout_state(root, rollout_id) != "success":
        raise ValueError("Cannot publish a clip from an unsuccessful rollout")
    source = contained_path(root, "held", record.get("rollout_id") or "standalone", name)
    target = contained_path(root, "clips", record["suite"], name)
    journal = contained_path(root, ".publishing", f"{record['clip_id']}.json")
    _atomic_json(journal, record)
    if source.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            existing = json.loads(contained_path(target, "clip.json").read_text(encoding="utf-8"))
            if existing["clip_id"] != record["clip_id"]:
                raise ValueError("Collection folder name collision")
            shutil.rmtree(source)
        else:
            os.replace(source, target)
    if not target.is_dir():
        raise FileNotFoundError(target)
    record.pop("held_until_task_success", None)
    record["demo"] = f"{record['suite']}/{name}/demo_0"
    _atomic_json(contained_path(target, "clip.json"), record)
    _link_training_view(root, record["suite"], name, target)
    journal.unlink()


def _recover_publications(root: Path, rollout_id: str | None = None) -> list[str]:
    """Replay interrupted publications while the dataset writer lock is held."""
    moved = []
    for journal in sorted(contained_path(root, ".publishing").glob("*.json")):
        record = json.loads(contained_path(root, ".publishing", journal.name).read_text(encoding="utf-8"))
        validate_clip_metadata(record)
        if journal.stem != record["clip_id"]:
            raise ValueError("Publication journal identifier mismatch")
        record_rollout = record.get("rollout_id")
        if rollout_id is not None and record_rollout != rollout_id:
            continue
        _publish_clip(root, record)
        moved.append(record["clip_id"])
    # A crash can also occur after success was recorded but before the first
    # per-clip journal was created. Those complete sources are still in held/.
    for rollout_dir in sorted(contained_path(root, "held").glob("*")):
        if rollout_id is not None and rollout_dir.name != rollout_id:
            continue
        if rollout_dir.name == "standalone" or rollout_state(root, rollout_dir.name) == "success":
            for folder in sorted(contained_path(root, "held", rollout_dir.name).glob("*")):
                if folder.name.startswith("."):
                    continue
                path = contained_path(root, "held", rollout_dir.name, folder.name, "clip.json")
                record = json.loads(path.read_text(encoding="utf-8"))
                if (clip_folder_name(record) != folder.name
                        or (record.get("rollout_id") or "standalone") != rollout_dir.name):
                    raise ValueError("Held clip identity does not match its directory")
                _publish_clip(root, record)
                moved.append(record["clip_id"])
    return moved


def recover_publications(dataset_root: Path) -> None:
    """Repair successful publications on driver/reviewer restart without a new review."""
    root = Path(dataset_root).resolve()
    with _writer_lock(root):
        _recover_publications(root)


def _rollout_file(root: Path, rollout_id: str) -> Path:
    return contained_path(root, ".rollouts", f"{validate_id(rollout_id)}.json")


def rollout_state(root: Path, rollout_id: str) -> str:
    try:
        return json.loads(_rollout_file(Path(root), rollout_id).read_text(encoding="utf-8"))["state"]
    except (FileNotFoundError, json.JSONDecodeError, KeyError):
        return "running"


def start_rollout(dataset_root: Path, rollout_id: str, info: dict[str, Any]) -> None:
    root = Path(dataset_root)
    with _writer_lock(root):
        _recover_publications(root)
        _atomic_json(_rollout_file(root, rollout_id), {
            "state": "running", "started_at": datetime.now(timezone.utc).isoformat(), **info,
        })


def mark_rollout_success(dataset_root: Path, rollout_id: str) -> list[str]:
    """Record task success and move the rollout's held clips into the training view."""
    root = Path(dataset_root)
    with _writer_lock(root):
        _set_rollout_state(root, rollout_id, "success")
        moved = _recover_publications(root, rollout_id)
        shutil.rmtree(contained_path(root, "held", rollout_id), ignore_errors=True)
    return moved


def mark_rollout_failed(dataset_root: Path, rollout_id: str) -> list[str]:
    """Record that the rollout ended without task success and drop its held clips."""
    root = Path(dataset_root)
    dropped: list[str] = []
    with _writer_lock(root):
        if rollout_state(root, rollout_id) == "success":
            return dropped
        _set_rollout_state(root, rollout_id, "failed")
        for folder in sorted(contained_path(root, "held", rollout_id).glob("*")):
            if folder.name.startswith("."):
                continue
            clip_file = contained_path(root, "held", rollout_id, folder.name, "clip.json")
            if clip_file.is_file():
                record = json.loads(clip_file.read_text(encoding="utf-8"))
                meta = {k: v for k, v in record.items()
                        if k not in ("demo", "review", "reviewed_at", "held_until_task_success")}
                _discard(root, meta, record["review"], "task_failed")
                dropped.append(record["clip_id"])
        shutil.rmtree(contained_path(root, "held", rollout_id), ignore_errors=True)
    return dropped


def _set_rollout_state(root: Path, rollout_id: str, state: str) -> None:
    path = _rollout_file(root, rollout_id)
    try:
        current = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        current = {}
    current.update(state=state, ended_at=datetime.now(timezone.utc).isoformat())
    _atomic_json(path, current)


def _discard(root: Path, meta: dict[str, Any], review: dict[str, Any], dropped_by: str) -> dict[str, Any]:
    validate_clip_metadata(meta)
    record = _record(meta, review, demo=None)
    record["dropped_by"] = dropped_by
    _atomic_json(contained_path(root, "discarded", f"{meta['clip_id']}.json"), record)
    _remove_discarded_artifacts(root, meta)
    return record


def _remove_discarded_artifacts(root: Path, meta: dict[str, Any]) -> None:
    """Keep a durable discard authoritative over any interrupted publication."""
    name = clip_folder_name(meta)
    target = contained_path(root, "clips", meta["suite"], name)
    source = contained_path(root, "held", meta.get("rollout_id") or "standalone", name)
    for folder in (source, target):
        if folder.exists():
            record = json.loads(contained_path(folder, "clip.json").read_text(encoding="utf-8"))
            if record["clip_id"] != meta["clip_id"]:
                raise ValueError("Collection folder name collision")
    # Remove the discovery entry before its data, in the opposite publication order.
    contained_path(root, "train", "annotations", meta["suite"], name).unlink(missing_ok=True)
    contained_path(root, "train", "hdf5", meta["suite"], f"{name}_demo.hdf5").unlink(missing_ok=True)
    for folder in (source, target):
        if folder.exists():
            shutil.rmtree(folder)
    contained_path(root, ".publishing", f"{meta['clip_id']}.json").unlink(missing_ok=True)


def write_review_record(
    dataset_root: Path,
    meta: dict[str, Any],
    review: dict[str, Any],
) -> dict[str, Any]:
    """Record a discarded clip; it keeps no frames."""
    validate_clip_metadata(meta)
    record = _record(meta, review, demo=None)
    with _writer_lock(Path(dataset_root)):
        _atomic_json(contained_path(dataset_root, "discarded", f"{meta['clip_id']}.json"), record)
        _remove_discarded_artifacts(Path(dataset_root), meta)
    return record


def _record(meta: dict[str, Any], review: dict[str, Any], *, demo: str | None) -> dict[str, Any]:
    return {
        **{key: value for key, value in meta.items() if key != "schema_version"},
        "schema_version": "Emerge.collection_record.v1",
        "demo": demo,
        "review": review,
        "reviewed_at": datetime.now(timezone.utc).isoformat(),
    }
