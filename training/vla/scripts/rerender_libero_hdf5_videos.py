#!/usr/bin/env python3
"""Re-render LIBERO demonstrations at native high resolution, then caption them.

Unlike exporting ``obs/agentview_rgb``, this program reconstructs the MuJoCo
scene and renders every recorded simulator state at the requested resolution.
The resulting 512x512 (or larger) images therefore contain real renderer detail
instead of interpolated 128x128 pixels.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import h5py
import numpy as np

# Make the sibling ``scripts`` package importable for direct script invocation.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.export_libero_hdf5_videos import ExportJob
from scripts.export_libero_hdf5_videos import build_jobs
from scripts.generate_typical_skill_videos import main as generate_captioned_clips


def _positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="True high-resolution LIBERO state re-rendering plus representative captioned clips.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--hdf5-root", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Final captioned video directory.")
    parser.add_argument(
        "--raw-output",
        type=Path,
        help="Full-trajectory re-render directory; defaults beside --output with a _source suffix.",
    )
    parser.add_argument("--per-skill", type=_positive_int, default=3)
    parser.add_argument("--skills", nargs="+")
    parser.add_argument("--width", type=_positive_int, default=512)
    parser.add_argument("--height", type=_positive_int, default=512)
    parser.add_argument("--camera", choices=("agentview", "eye_in_hand"), default="agentview")
    parser.add_argument("--crf", type=int, default=10)
    parser.add_argument("--preset", default="slow")
    parser.add_argument("--subtitle-position", choices=("auto", "top", "bottom"), default="auto")
    parser.add_argument("--libero-repo", type=Path, help="LIBERO checkout containing libero/libero/envs.")
    parser.add_argument("--renderer-python", type=Path, help="Python with robosuite, numpy and imageio-ffmpeg.")
    parser.add_argument("--no-xvfb", action="store_true", help="Use an existing DISPLAY instead of xvfb-run.")
    parser.add_argument("--no-rotate", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--source-only", action="store_true", help="Render full trajectories but skip subtitles.")
    parser.add_argument("--limit", type=_positive_int, help="Limit source trajectories for a smoke test.")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _first_existing(candidates: list[Path], predicate) -> Path | None:
    for candidate in candidates:
        resolved = candidate.expanduser().resolve()
        if predicate(resolved):
            return resolved
    return None


def resolve_libero_repo(explicit: Path | None) -> Path:
    candidates = ([explicit] if explicit else []) + [
        _repo_root() / "third_party" / "libero_plus",
    ]
    found = _first_existing(
        [path for path in candidates if path is not None],
        lambda path: (path / "libero" / "libero" / "envs" / "env_wrapper.py").is_file(),
    )
    if found is None:
        raise FileNotFoundError(
            "No populated LIBERO checkout found. Run "
            "'git submodule update --init third_party/libero_plus' from the repository root, "
            "or pass --libero-repo."
        )
    return found


def resolve_renderer_python(explicit: Path | None) -> Path:
    candidates = ([explicit] if explicit else []) + [
        _repo_root() / "training" / "vla" / ".venv-video" / "bin" / "python",
        Path(sys.executable),
    ]
    for candidate in candidates:
        if candidate is None:
            continue
        # Do not resolve this symlink: invoking ``.venv/bin/python`` through its
        # real /usr/bin target would discard the virtual environment packages.
        executable = candidate.expanduser().absolute()
        if executable.is_file():
            return executable
    raise FileNotFoundError("No renderer Python found; pass --renderer-python.")


def _decode_attr(value: object) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)


def resolve_bddl(source: h5py.File, libero_repo: Path) -> Path:
    value = _decode_attr(source["data"].attrs["bddl_file_name"])
    marker = "bddl_files/"
    normalized = value.replace("\\", "/")
    if marker not in normalized:
        raise ValueError(f"Unrecognized HDF5 bddl_file_name: {value}")
    relative = normalized.split(marker, 1)[1]
    result = libero_repo / "libero" / "libero" / "bddl_files" / relative
    if not result.is_file():
        raise FileNotFoundError(f"BDDL file not found in LIBERO checkout: {result}")
    return result


def validate_states(job: ExportJob, source: h5py.File) -> np.ndarray:
    path = f"data/{job.demo_key}/states"
    if path not in source:
        raise KeyError(f"Missing {path} in {job.hdf5_path}")
    states = source[path][...]
    if states.ndim != 2 or states.shape[0] == 0:
        raise ValueError(f"Expected non-empty [frames,state_dim] at {path}, got {states.shape}")
    if job.expected_frames is not None and states.shape[0] != job.expected_frames:
        raise ValueError(
            f"Frame mismatch for {job.episode_id}: annotation={job.expected_frames}, states={states.shape[0]}"
        )
    return states


def run_worker_group(
    jobs: list[ExportJob],
    *,
    libero_repo: Path,
    renderer_python: Path,
    width: int,
    height: int,
    crf: int,
    preset: str,
    camera: str,
    rotate: bool,
    use_xvfb: bool,
    overwrite: bool,
) -> None:
    pending = [job for job in jobs if overwrite or not job.output_path.is_file()]
    if not pending:
        print(f"existing: {len(jobs)} video(s) from {jobs[0].hdf5_path.name}")
        return
    with tempfile.TemporaryDirectory(prefix="libero-rerender-") as temp_name:
        temp = Path(temp_name)
        with h5py.File(pending[0].hdf5_path, "r") as source:
            bddl = resolve_bddl(source, libero_repo)
            arrays = {job.demo_key: validate_states(job, source) for job in pending}
        bundle = temp / "states.npz"
        np.savez(bundle, **arrays)
        job_file = temp / "jobs.json"
        job_file.write_text(
            json.dumps(
                [
                    {"demo_key": job.demo_key, "fps": job.fps, "output": str(job.output_path)}
                    for job in pending
                ],
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        worker = Path(__file__).with_name("_libero_rerender_worker.py")
        command = [
            str(renderer_python),
            str(worker),
            "--bundle",
            str(bundle),
            "--jobs",
            str(job_file),
            "--bddl",
            str(bddl),
            "--libero-repo",
            str(libero_repo),
            "--libero-config",
            str(temp / "config"),
            "--width",
            str(width),
            "--height",
            str(height),
            "--camera",
            "agentview_image" if camera == "agentview" else "robot0_eye_in_hand_image",
            "--crf",
            str(crf),
            "--preset",
            preset,
        ]
        if not rotate:
            command.append("--no-rotate")
        environment = os.environ.copy()
        environment["MUJOCO_GL"] = "glx"
        if use_xvfb:
            xvfb = shutil.which("xvfb-run")
            if xvfb is None:
                raise FileNotFoundError("xvfb-run is required on a headless machine; install it or use --no-xvfb.")
            command = [xvfb, "-a", *command]
        print(f"task: {pending[0].hdf5_path.name} ({len(pending)} demo(s), {width}x{height})")
        subprocess.run(command, check=True, env=environment)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    hdf5_root = args.hdf5_root.expanduser().resolve()
    annotations = args.annotations.expanduser().resolve()
    output = args.output.expanduser().resolve()
    raw_output = (
        args.raw_output.expanduser().resolve()
        if args.raw_output
        else output.with_name(f"{output.name}_source")
    )
    libero_repo = resolve_libero_repo(args.libero_repo)
    renderer_python = resolve_renderer_python(args.renderer_python)
    jobs = build_jobs(
        annotations,
        hdf5_root,
        raw_output,
        "agentview_rgb" if args.camera == "agentview" else "eye_in_hand_rgb",
        args.per_skill,
        args.skills,
    )
    if args.limit:
        jobs = jobs[: args.limit]
    if not jobs:
        raise ValueError("No trajectories selected")

    print(f"Selected {len(jobs)} state trajectories for true {args.width}x{args.height} re-rendering.")
    print(f"LIBERO: {libero_repo}")
    print(f"Renderer Python: {renderer_python}")
    print(f"Source videos: {raw_output}")
    print(f"Final videos: {output}")
    if args.dry_run:
        for job in jobs:
            with h5py.File(job.hdf5_path, "r") as source:
                resolve_bddl(source, libero_repo)
                validate_states(job, source)
        print("Dry run passed: all selected states and BDDL files are available.")
        return 0

    grouped: dict[Path, list[ExportJob]] = defaultdict(list)
    for job in jobs:
        grouped[job.hdf5_path].append(job)
    for group in grouped.values():
        run_worker_group(
            group,
            libero_repo=libero_repo,
            renderer_python=renderer_python,
            width=args.width,
            height=args.height,
            crf=args.crf,
            preset=args.preset,
            camera=args.camera,
            rotate=not args.no_rotate,
            use_xvfb=not args.no_xvfb,
            overwrite=args.overwrite,
        )

    manifest = {
        "schema_version": 1,
        "render": "MuJoCo state replay (not RGB upscaling)",
        "width": args.width,
        "height": args.height,
        "camera": args.camera,
        "libero_repo": str(libero_repo),
        "videos": [str(job.output_path) for job in jobs],
    }
    raw_output.mkdir(parents=True, exist_ok=True)
    (raw_output / "rerender_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if args.source_only:
        print(f"Done: high-resolution source videos are in {raw_output}")
        return 0

    caption_args = [
        "--annotations",
        str(annotations),
        "--videos",
        str(raw_output),
        "--output",
        str(output),
        "--per-skill",
        str(args.per_skill),
        "--subtitle-position",
        args.subtitle_position,
        "--scale",
        "1",
        "--crf",
        str(args.crf),
        "--preset",
        args.preset,
    ]
    if args.skills:
        caption_args.extend(["--skills", *args.skills])
    if args.overwrite:
        caption_args.append("--overwrite")
    result = generate_captioned_clips(caption_args)
    if result:
        return result
    print(f"Done: final high-resolution captioned clips are in {output}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, KeyError, ValueError, subprocess.CalledProcessError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
