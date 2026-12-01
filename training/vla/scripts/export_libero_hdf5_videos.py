#!/usr/bin/env python3
"""Export annotation-aligned LIBERO HDF5 RGB observations to MP4 videos."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import as_completed
from dataclasses import asdict
from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys

import h5py
import imageio_ffmpeg
import numpy as np

# Make the sibling ``scripts`` package importable when invoked as
# ``python scripts/export_libero_hdf5_videos.py``.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.generate_typical_skill_videos import load_episodes
from scripts.generate_typical_skill_videos import segment_candidate
from scripts.generate_typical_skill_videos import select_typical


@dataclass(frozen=True)
class ExportJob:
    hdf5_path: Path
    demo_key: str
    output_path: Path
    annotation_path: Path
    episode_id: str
    camera: str
    fps: float
    expected_frames: int | None


def _positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export LIBERO HDF5 camera frames to annotation-aligned MP4 files.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--hdf5-root", type=Path, required=True, help="Root containing suite/*_demo.hdf5 files.")
    parser.add_argument("--annotations", type=Path, required=True, help="Per-demo annotation directory.")
    parser.add_argument("--output", type=Path, required=True, help="Destination video root.")
    parser.add_argument(
        "--camera",
        choices=("agentview_rgb", "eye_in_hand_rgb"),
        default="agentview_rgb",
        help="HDF5 observation camera to export.",
    )
    parser.add_argument(
        "--per-skill",
        type=_positive_int,
        help="Export only the episodes needed for this many representative examples per skill; omit for all demos.",
    )
    parser.add_argument("--skills", nargs="+", help="With --per-skill, only select these skills.")
    parser.add_argument("--workers", type=_positive_int, default=4, help="Concurrent FFmpeg encoders.")
    parser.add_argument(
        "--limit", type=_positive_int, help="Export at most this many videos (useful for a smoke test)."
    )
    parser.add_argument("--crf", type=int, default=0, help="x264 quality; 0 is lossless in the output YUV space.")
    parser.add_argument("--preset", default="medium", help="x264 encoding preset.")
    parser.add_argument(
        "--no-rotate",
        action="store_true",
        help="Do not rotate LIBERO frames 180 degrees. Rotation matches the training conversion by default.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Replace existing videos.")
    parser.add_argument("--dry-run", action="store_true", help="Validate and list mappings without encoding.")
    return parser.parse_args(argv)


def episode_hdf5_mapping(relative_stem: Path, hdf5_root: Path) -> tuple[Path, str]:
    """Map suite/task/demo_N.json to suite/task_demo.hdf5::data/demo_N."""
    if len(relative_stem.parts) < 3 or not re_demo_name(relative_stem.name):
        raise ValueError(f"Expected annotation path suite/task/demo_N.json, got {relative_stem}")
    task_dir = relative_stem.parent
    hdf5_path = hdf5_root / task_dir.parent / f"{task_dir.name}_demo.hdf5"
    return hdf5_path, relative_stem.name


def re_demo_name(value: str) -> bool:
    prefix, separator, number = value.rpartition("_")
    return prefix == "demo" and separator == "_" and number.isdigit()


def build_jobs(
    annotations: Path,
    hdf5_root: Path,
    output_root: Path,
    camera: str,
    per_skill: int | None,
    skills: list[str] | None,
) -> list[ExportJob]:
    episodes = load_episodes(annotations)
    selected_episode_keys: set[tuple[Path, str]] | None = None
    if per_skill is not None:
        candidates = []
        requested = {skill.casefold() for skill in skills} if skills else None
        for episode in episodes:
            for index, segment in enumerate(episode.segments):
                candidate = segment_candidate(episode, index, segment, Path("unused.mp4"))
                if candidate is not None and (requested is None or candidate.skill.casefold() in requested):
                    candidates.append(candidate)
        selected = select_typical(candidates, per_skill)
        if requested is not None:
            missing = requested - set(selected)
            if missing:
                raise ValueError(f"No annotated segments for requested skills: {sorted(missing)}")
        selected_episode_keys = {
            (candidate.episode.source_path, candidate.episode.key)
            for candidates_for_skill in selected.values()
            for candidate in candidates_for_skill
        }

    jobs: list[ExportJob] = []
    seen_outputs: set[Path] = set()
    for episode in episodes:
        if selected_episode_keys is not None and (episode.source_path, episode.key) not in selected_episode_keys:
            continue
        hdf5_path, demo_key = episode_hdf5_mapping(episode.relative_stem, hdf5_root)
        output_path = output_root / episode.relative_stem.with_suffix(".mp4")
        if output_path in seen_outputs:
            continue
        seen_outputs.add(output_path)
        jobs.append(
            ExportJob(
                hdf5_path=hdf5_path,
                demo_key=demo_key,
                output_path=output_path,
                annotation_path=episode.source_path,
                episode_id=episode.episode_id,
                camera=camera,
                fps=episode.fps,
                expected_frames=episode.total_frames,
            )
        )
    return sorted(jobs, key=lambda job: job.output_path.as_posix())


def validate_job(job: ExportJob) -> tuple[int, int, int]:
    if not job.hdf5_path.is_file():
        raise FileNotFoundError(f"HDF5 file not found: {job.hdf5_path}")
    dataset_path = f"data/{job.demo_key}/obs/{job.camera}"
    with h5py.File(job.hdf5_path, "r") as source:
        if dataset_path not in source:
            raise KeyError(f"Missing {dataset_path} in {job.hdf5_path}")
        dataset = source[dataset_path]
        if len(dataset.shape) != 4 or dataset.shape[-1] != 3 or dataset.dtype != np.uint8:
            raise ValueError(f"Expected uint8 [frames,height,width,3], got {dataset.shape} {dataset.dtype}")
        frames, height, width, _ = dataset.shape
    if job.expected_frames is not None and frames != job.expected_frames:
        raise ValueError(f"Frame mismatch for {job.episode_id}: annotation={job.expected_frames}, HDF5={frames}")
    return frames, height, width


def export_job(job: ExportJob, *, rotate: bool, crf: int, preset: str, overwrite: bool) -> dict:
    frame_count, height, width = validate_job(job)
    job.output_path.parent.mkdir(parents=True, exist_ok=True)
    if job.output_path.exists() and not overwrite:
        return {**asdict(job), "frames": frame_count, "width": width, "height": height, "status": "existing"}
    temporary = job.output_path.with_name(f".{job.output_path.stem}.partial.mp4")
    temporary.unlink(missing_ok=True)
    writer = imageio_ffmpeg.write_frames(
        str(temporary),
        (width, height),
        fps=job.fps,
        codec="libx264",
        pix_fmt_in="rgb24",
        pix_fmt_out="yuv420p",
        output_params=["-preset", preset, "-crf", str(crf), "-movflags", "+faststart"],
        ffmpeg_log_level="error",
    )
    writer.send(None)
    dataset_path = f"data/{job.demo_key}/obs/{job.camera}"
    try:
        with h5py.File(job.hdf5_path, "r") as source:
            dataset = source[dataset_path]
            for index in range(frame_count):
                frame = dataset[index]
                if rotate:
                    frame = frame[::-1, ::-1]
                writer.send(np.ascontiguousarray(frame))
        writer.close()
        writer = None
        os.replace(temporary, job.output_path)
    finally:
        if writer is not None:
            writer.close()
        temporary.unlink(missing_ok=True)
    return {**asdict(job), "frames": frame_count, "width": width, "height": height, "status": "written"}


def _json_ready(value: object) -> object:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {key: _json_ready(item) for key, item in value.items()}
    return value


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    hdf5_root = args.hdf5_root.expanduser().resolve()
    annotations = args.annotations.expanduser().resolve()
    output_root = args.output.expanduser().resolve()
    jobs = build_jobs(annotations, hdf5_root, output_root, args.camera, args.per_skill, args.skills)
    if args.limit:
        jobs = jobs[: args.limit]
    if not jobs:
        raise ValueError("No export jobs selected")
    print(f"Selected {len(jobs)} videos ({args.camera}, rotate={not args.no_rotate}).")
    for job in jobs[:20]:
        print(f"  {job.hdf5_path.name}::{job.demo_key} -> {job.output_path}")
    if len(jobs) > 20:
        print(f"  ... and {len(jobs) - 20} more")
    if args.dry_run:
        for job in jobs:
            validate_job(job)
        print("Dry run passed: every selected annotation matches an HDF5 demo and frame count.")
        return 0

    results: list[dict] = []
    failures: list[str] = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(
                export_job,
                job,
                rotate=not args.no_rotate,
                crf=args.crf,
                preset=args.preset,
                overwrite=args.overwrite,
            ): job
            for job in jobs
        }
        for completed, future in enumerate(as_completed(futures), 1):
            job = futures[future]
            try:
                result = future.result()
                results.append(result)
                print(f"[{completed}/{len(jobs)}] {result['status']}: {job.output_path}")
            except Exception as exc:
                failures.append(f"{job.output_path}: {exc}")
                print(f"[{completed}/{len(jobs)}] failed: {job.output_path}: {exc}", file=sys.stderr)
    output_root.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema_version": 1,
        "camera": args.camera,
        "rotate_180": not args.no_rotate,
        "codec": "libx264",
        "pixel_format": "yuv420p",
        "crf": args.crf,
        "videos": [_json_ready(result) for result in sorted(results, key=lambda item: str(item["output_path"]))],
        "failures": failures,
    }
    manifest_path = output_root / "export_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Done: {len(results)} succeeded, {len(failures)} failed; manifest={manifest_path}")
    return 1 if failures else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, KeyError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
