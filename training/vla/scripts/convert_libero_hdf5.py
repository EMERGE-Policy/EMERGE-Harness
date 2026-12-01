"""Convert official LIBERO HDF5 + per-demo skill JSON to the pinned LeRobot v2.1 format.

CPU-only; lossless PNG images embedded in parquet, no video codec dependency.
No frames are removed or shifted. Only declared skill frames enter normalization
statistics; action statistics include segment-end-padded chunks of action_horizon.
Run --validate-only first. Existing output directories are never overwritten.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import h5py
import numpy as np

# Prefer this checkout even when invoking the script using the old AtomicVLA venv.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from openpi.training.skill_taxonomy import resolve_skills, skill_name, validate_skills

SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
IMAGE_KEYS = {
    "observation.images.image": "agentview_rgb",
    "observation.images.image2": "eye_in_hand_rgb",
}


def checked_int(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer: {value!r}")
    return value


def adapt_annotation(raw: dict, *, allow_pending: bool, allowed_skills=None) -> dict:
    """Validate full, disjoint frame coverage and adapt to the existing skill loader."""
    status = raw.get("annotation_status")
    if status != "approved" and not (status == "pending_validation" and allow_pending):
        raise ValueError(f"Annotation status {status!r}; pending_validation needs --allow-pending-validation")
    if raw.get("frame_index_base") != 0 or raw.get("interval_convention") != "closed":
        raise ValueError("Expected zero-based, closed frame intervals")
    if raw.get("fps") != 20:
        raise ValueError(f"Expected original 20 Hz frames, got {raw.get('fps')}")
    n = checked_int(raw["total_frames"], "total_frames")
    if n < 1 or not raw.get("segments") or not str(raw.get("source_task", "")).strip():
        raise ValueError("Expected nonempty trajectory, segments, and source_task")
    coverage = np.zeros(n, dtype=np.int16)
    segments = []
    for label, intervals in (
        ("labelled", raw["segments"]),
        ("unlabelled", raw.get("unlabelled_intervals", [])),
    ):
        previous_start = -1
        for segment in intervals:
            start = checked_int(segment["start_frame"], "start_frame")
            end = checked_int(segment["end_frame"], "end_frame")
            if not 0 <= start <= end < n or start < previous_start:
                raise ValueError(f"Invalid/unsorted {label} interval [{start}, {end}] for {n} frames")
            previous_start = start
            if segment.get("needs_review", False):
                raise ValueError(f"Segment explicitly needs_review: {segment}")
            coverage[start:end + 1] += 1
            if label == "unlabelled":
                continue
            semantic = skill_name(str(segment["skill"]))
            if allowed_skills is not None and semantic not in allowed_skills:
                raise ValueError(f"Undeclared skill {semantic!r}")
            prompt = str(segment["task"]).strip()
            if not prompt or prompt.split()[0].lower() != semantic:
                raise ValueError(f"Local prompt does not match {semantic!r}: {prompt!r}")
            segments.append({
                "start_frame": start,
                "end_frame": end,
                "primary_action_verb": semantic,
                "local_instruction": prompt,
            })
    if np.any(coverage != 1):
        raise ValueError(
            f"Every frame must be covered exactly once: missing={int((coverage == 0).sum())}, "
            f"overlapping={int((coverage > 1).sum())}"
        )
    return {
        "total_frames": n,
        "fps": 20,
        "frame_index_base": 0,
        "interval_convention": "closed",
        "annotation_status": status,
        "source_task": raw["source_task"],
        "segments": segments,
        "unlabelled_intervals": raw.get("unlabelled_intervals", []),
    }


def read_vectors(demo: h5py.Group) -> tuple[np.ndarray, np.ndarray]:
    obs = demo["obs"]
    state = np.concatenate([obs["ee_pos"][:], obs["ee_ori"][:], obs["gripper_states"][:]], axis=1)
    return state.astype(np.float32), np.asarray(demo["actions"], dtype=np.float32)


def validate_demo(demo: h5py.Group, annotation: dict) -> None:
    n = annotation["total_frames"]
    expected = {
        "actions": (n, 7),
        "obs/ee_pos": (n, 3),
        "obs/ee_ori": (n, 3),
        "obs/gripper_states": (n, 2),
        "obs/agentview_rgb": (n, 128, 128, 3),
        "obs/eye_in_hand_rgb": (n, 128, 128, 3),
    }
    for key, shape in expected.items():
        if demo[key].shape != shape:
            raise ValueError(f"{key}: expected {shape}, got {demo[key].shape}")
    for key in IMAGE_KEYS.values():
        if demo[f"obs/{key}"].dtype != np.uint8:
            raise ValueError(f"Expected uint8 RGB: {key}")
    state, actions = read_vectors(demo)
    if not np.isfinite(state).all() or not np.isfinite(actions).all():
        raise ValueError("Non-finite state/action values")


def rotate_image(image: np.ndarray) -> np.ndarray:
    """Match robot/vla/mujoco_policy_executor.py::_prepare_image on raw LIBERO RGB."""
    return np.ascontiguousarray(image[::-1, ::-1])


def segment_chunks(actions: np.ndarray, start: int, end: int, horizon: int) -> np.ndarray:
    indices = np.minimum(np.arange(start, end + 1)[:, None] + np.arange(horizon), end)
    return actions[indices]


def build_plan(args) -> tuple[list[dict], dict]:
    plan = []
    report = {"episodes": 0, "frames": 0, "labelled_frames": 0, "unlabelled_frames": 0}
    statuses, skills, bank_frames = Counter(), Counter(), Counter()
    for suite in args.suites:
        suite_dir = args.annotations_dir / suite
        if not suite_dir.is_dir():
            raise FileNotFoundError(suite_dir)
        tasks = sorted(p for p in suite_dir.iterdir() if p.is_dir())
        if not tasks:
            raise ValueError(f"No annotated tasks in {suite_dir}")
        for task_dir in tasks:
            source = args.hdf5_root / suite / f"{task_dir.name}_demo.hdf5"
            annotations = sorted(
                task_dir.glob("demo_*.json"), key=lambda p: int(p.stem.removeprefix("demo_"))
            )
            if not annotations:
                raise ValueError(f"No demo annotations in {task_dir}")
            with h5py.File(source, "r") as handle:
                for path in annotations:
                    if args.max_episodes is not None and len(plan) >= args.max_episodes:
                        break
                    try:
                        text = path.read_text(encoding="utf-8")
                        annotation = adapt_annotation(
                            json.loads(text), allow_pending=args.allow_pending_validation,
                            allowed_skills=args.skills,
                        )
                        validate_demo(handle[f"data/{path.stem}"], annotation)
                    except Exception as error:
                        raise ValueError(f"{path}: {error}") from error
                    record = {
                        "episode_index": len(plan),
                        "suite": suite,
                        "task": task_dir.name,
                        "demo": path.stem,
                        "hdf5": str(source),
                        "annotation_path": str(path),
                        "annotation_sha256": hashlib.sha256(text.encode()).hexdigest(),
                        "annotation": annotation,
                    }
                    plan.append(record)
                    statuses[annotation["annotation_status"]] += 1
                    report["frames"] += annotation["total_frames"]
                    for segment in annotation["segments"]:
                        length = segment["end_frame"] - segment["start_frame"] + 1
                        skills[segment["primary_action_verb"]] += 1
                        bank_frames[segment["primary_action_verb"]] += length
                        report["labelled_frames"] += length
            if args.max_episodes is not None and len(plan) >= args.max_episodes:
                break
        if args.max_episodes is not None and len(plan) >= args.max_episodes:
            break
    if not plan:
        raise ValueError("No episodes selected")
    report.update(
        episodes=len(plan),
        unlabelled_frames=report["frames"] - report["labelled_frames"],
        annotation_statuses=dict(statuses),
        semantic_segments=dict(skills),
        bank_frames=dict(bank_frames),
        skills=list(resolve_skills(skills, args.skills)),
    )
    return plan, report


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def convert(args, plan: list[dict], report: dict) -> None:
    # Import Torch before LeRobot (avoids the native import-order issue on the training host).
    import torch  # noqa: F401
    from lerobot.common.datasets.lerobot_dataset import CODEBASE_VERSION, LeRobotDataset

    from openpi.shared import normalize

    if CODEBASE_VERSION != "v2.1":
        raise RuntimeError(f"Use the pinned LeRobot v2.1 environment, got {CODEBASE_VERSION}")
    if args.output_root.exists():
        raise FileExistsError(f"Refusing existing output directory: {args.output_root}; use a new directory")
    features = {
        name: {"dtype": "image", "shape": (128, 128, 3), "names": ["height", "width", "channel"]}
        for name in IMAGE_KEYS
    }
    features.update({
        "observation.state": {
            "dtype": "float32", "shape": (8,),
            "names": ["eef_x", "eef_y", "eef_z", "axisangle_x", "axisangle_y", "axisangle_z",
                      "gripper_qpos_0", "gripper_qpos_1"],
        },
        "action": {"dtype": "float32", "shape": (7,), "names": [f"action_{i}" for i in range(7)]},
    })
    dataset = LeRobotDataset.create(
        repo_id=args.repo_id, root=args.output_root, robot_type="panda", fps=20,
        features=features, use_videos=False, image_writer_threads=4,
    )
    marker = args.output_root / "CONVERSION_INCOMPLETE"
    marker.write_text("Do not train until conversion_report.json has completed=true.\n")
    metadata = {
        **report, "completed": False, "repo_id": args.repo_id, "fps": 20,
        "skill_taxonomy": "independent_configurable",
        "action_horizon": args.action_horizon, "image_transform": "raw_rgb_rot180",
        "image_storage": "lossless_png_in_parquet",
        "skill_bank_mapping": {name: name for name in report["skills"]},
        "stats_sampling": "each labelled start once; actions use endpoint-padded chunks; no skill balancing",
        "hdf5_root": str(args.hdf5_root), "annotations_dir": str(args.annotations_dir),
    }
    write_json(args.output_root / "conversion_report.json", metadata)
    merged = {str(p["episode_index"]): p["annotation"] for p in plan}
    write_json(args.output_root / "annotations.json", merged)
    write_json(args.output_root / "episode_map.json", [
        {key: value for key, value in record.items() if key != "annotation"} for record in plan
    ])
    state_stats, action_stats = normalize.RunningStats(), normalize.RunningStats()
    try:
        for record in plan:
            with h5py.File(record["hdf5"], "r") as handle:
                demo = handle[f"data/{record['demo']}"]
                annotation = record["annotation"]
                state, actions = read_vectors(demo)
                for frame in range(annotation["total_frames"]):
                    sample = {
                        "observation.state": state[frame],
                        "action": actions[frame],
                        "task": annotation["source_task"],
                    }
                    for name, source_key in IMAGE_KEYS.items():
                        sample[name] = rotate_image(demo[f"obs/{source_key}"][frame])
                    dataset.add_frame(sample)
                dataset.save_episode()
                # This writer otherwise retains every episode's embedded PNGs in RAM.
                # Tables are already persisted; subsequent writes only need an empty schema.
                dataset.hf_dataset = dataset.create_hf_dataset()
                for segment in annotation["segments"]:
                    start, end = segment["start_frame"], segment["end_frame"]
                    state_stats.update(state[start:end + 1].astype(np.float64))
                    action_stats.update(segment_chunks(
                        actions, start, end, args.action_horizon
                    ).astype(np.float64))
            print(
                f"[{record['episode_index'] + 1}/{len(plan)}] "
                f"{record['suite']}/{record['task']}/{record['demo']}", flush=True,
            )
    finally:
        dataset.stop_image_writer()
    normalize.save(args.output_root / "assets" / args.repo_id, {
        "state": state_stats.get_statistics(), "actions": action_stats.get_statistics(),
    })
    metadata["completed"] = True
    write_json(args.output_root / "conversion_report.json", metadata)
    marker.unlink()
    print(f"Complete: {args.output_root}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hdf5-root", type=Path, required=True)
    parser.add_argument("--annotations-dir", type=Path, default=Path(__file__).resolve().parents[1] /
                        "data_split_json/libero_40tasks")
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--repo-id", default="libero_40tasks")
    parser.add_argument("--skills", nargs="+", help="Expected labels; omit to infer from annotations. No remapping.")
    parser.add_argument("--suites", nargs="+", choices=SUITES, default=list(SUITES))
    parser.add_argument("--action-horizon", type=int, default=10)
    parser.add_argument("--max-episodes", type=int)
    parser.add_argument("--allow-pending-validation", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    if args.skills is not None:
        try:
            args.skills = validate_skills(args.skills)
        except ValueError as error:
            parser.error(str(error))
    args.hdf5_root = args.hdf5_root.expanduser().resolve()
    args.annotations_dir = args.annotations_dir.expanduser().resolve()
    if not args.validate_only and args.output_root is None:
        parser.error("--output-root is required unless --validate-only")
    if args.action_horizon < 1 or (args.max_episodes is not None and args.max_episodes < 1):
        parser.error("--action-horizon and --max-episodes must be positive")
    if len(args.suites) != len(set(args.suites)):
        parser.error("--suites must not contain duplicates")
    if not args.repo_id or Path(args.repo_id).name != args.repo_id or args.repo_id in {".", ".."}:
        parser.error("--repo-id must be a simple local dataset name, without slashes")
    if args.output_root is not None:
        args.output_root = args.output_root.expanduser().resolve()
        if args.output_root.exists() and not args.validate_only:
            parser.error(f"Output already exists (will not overwrite): {args.output_root}")
    plan, report = build_plan(args)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    if not args.validate_only:
        convert(args, plan, report)


if __name__ == "__main__":
    main()
