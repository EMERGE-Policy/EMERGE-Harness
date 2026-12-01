#!/usr/bin/env python3
"""Render LIBERO state bundles in a Python environment containing robosuite.

This is an implementation detail of ``rerender_libero_hdf5_videos.py``.  It
deliberately does not import h5py: the locally available LIBERO environment is
Python 3.8, while the project's data environment owns the HDF5 dependency.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--jobs", type=Path, required=True)
    parser.add_argument("--bddl", type=Path, required=True)
    parser.add_argument("--libero-repo", type=Path, required=True)
    parser.add_argument("--libero-config", type=Path, required=True)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--height", type=int, required=True)
    parser.add_argument("--camera", default="agentview_image")
    parser.add_argument("--crf", type=int, default=10)
    parser.add_argument("--preset", default="slow")
    parser.add_argument("--no-rotate", action="store_true")
    return parser.parse_args()


def configure_libero(libero_repo: Path, config_dir: Path) -> None:
    package_root = libero_repo / "libero" / "libero"
    if not (package_root / "envs" / "env_wrapper.py").is_file():
        raise FileNotFoundError(
            f"Invalid LIBERO checkout {libero_repo}; expected "
            f"{package_root / 'envs' / 'env_wrapper.py'}"
        )
    config_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "benchmark_root": str(package_root),
        "bddl_files": str(package_root / "bddl_files"),
        "init_states": str(package_root / "init_files"),
        "datasets": str(package_root.parent / "datasets"),
        "assets": str(package_root / "assets"),
    }
    # Avoid importing PyYAML before LIBERO's Python path is configured.  These
    # paths are plain strings without YAML-special characters in normal use.
    lines = [f"{key}: {json.dumps(value)}" for key, value in config.items()]
    (config_dir / "config.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.environ["LIBERO_CONFIG_PATH"] = str(config_dir)
    sys.path.insert(0, str(libero_repo))


def render_video(env, states, job, args, np, imageio_ffmpeg) -> None:
    output = Path(job["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.stem}.partial.mp4")
    if temporary.exists():
        temporary.unlink()
    writer = imageio_ffmpeg.write_frames(
        str(temporary),
        (args.width, args.height),
        fps=float(job["fps"]),
        codec="libx264",
        pix_fmt_in="rgb24",
        # H.264 4:4:4 commonly produces a black screen in phone, browser, and
        # hardware-accelerated players. 4:2:0 is the interoperable MP4 format.
        pix_fmt_out="yuv420p",
        output_params=["-preset", args.preset, "-crf", str(args.crf), "-movflags", "+faststart"],
        ffmpeg_log_level="error",
    )
    writer.send(None)
    try:
        for state in states:
            observations = env.set_init_state(state)
            frame = observations[args.camera]
            if not args.no_rotate:
                frame = frame[::-1, ::-1]
            writer.send(np.ascontiguousarray(frame, dtype=np.uint8))
        writer.close()
        writer = None
        os.replace(str(temporary), str(output))
    finally:
        if writer is not None:
            writer.close()
        if temporary.exists():
            temporary.unlink()


def main() -> int:
    args = parse_args()
    # robosuite 1.4 forces EGL unless "glx" or "osmesa" is explicitly set.
    # The parent selects GLX under Xvfb on CPU-only hosts.
    os.environ.setdefault("MUJOCO_GL", "glx")
    configure_libero(args.libero_repo.resolve(), args.libero_config.resolve())

    import imageio_ffmpeg
    from libero.libero.envs import OffScreenRenderEnv
    import numpy as np

    jobs = json.loads(args.jobs.read_text(encoding="utf-8"))
    states_by_demo = np.load(str(args.bundle), allow_pickle=False)
    env = OffScreenRenderEnv(
        bddl_file_name=str(args.bddl.resolve()),
        camera_heights=args.height,
        camera_widths=args.width,
    )
    try:
        env.reset()
        for index, job in enumerate(jobs, 1):
            print(f"  render [{index}/{len(jobs)}] {job['demo_key']} -> {job['output']}", flush=True)
            render_video(env, states_by_demo[job["demo_key"]], job, args, np, imageio_ffmpeg)
    finally:
        states_by_demo.close()
        env.close()
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, KeyError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
