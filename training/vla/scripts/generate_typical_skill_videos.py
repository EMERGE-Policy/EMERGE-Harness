#!/usr/bin/env python3
"""Create representative skill clips with burned-in skill/instruction subtitles.

The input can be either a directory of per-episode JSON annotations, a single
per-episode JSON file, or a merged ``annotations.json`` keyed by episode id.
Both raw annotation fields (``skill``/``task``) and converted training fields
(``primary_action_verb``/``local_instruction``) are accepted.

The source image is never resized.  Burning subtitles necessarily requires a
video re-encode; the default x264 CRF 12/preset slow settings are visually
lossless for this use while keeping the result widely playable.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import textwrap
import unicodedata

VIDEO_SUFFIXES = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}


@dataclass(frozen=True)
class Episode:
    key: str
    episode_id: str
    source_path: Path
    relative_stem: Path
    source_task: str
    fps: float
    total_frames: int | None
    status: str
    segments: tuple[dict, ...]


@dataclass(frozen=True)
class Candidate:
    episode: Episode
    segment_index: int
    skill: str
    instruction: str
    start_frame: int
    end_frame: int
    confidence: float
    needs_review: bool
    video_path: Path

    @property
    def frame_count(self) -> int:
        return self.end_frame - self.start_frame + 1


@dataclass(frozen=True)
class VideoInfo:
    width: int
    height: int
    fps: float
    duration: float | None
    pixel_format: str | None


def _nonnegative_number(value: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("must be a non-negative number")
    return number


def _positive_number(value: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("must be a positive number")
    return number


def _positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a few representative, subtitled clips for every annotated skill.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--annotations", type=Path, required=True, help="Annotation JSON file or directory.")
    parser.add_argument("--videos", type=Path, required=True, help="Root containing the corresponding source videos.")
    parser.add_argument("--output", type=Path, required=True, help="Output directory; one subdirectory per skill.")
    parser.add_argument("--per-skill", type=_positive_int, default=3, help="Number of representative clips per skill.")
    parser.add_argument("--skills", nargs="+", help="Only generate these skills (case-insensitive).")
    parser.add_argument(
        "--video-map",
        type=Path,
        help="Optional JSON object mapping episode id, annotation-relative stem, or JSON path to a video path.",
    )
    parser.add_argument(
        "--camera",
        help="Required substring used to choose a camera when several videos match one episode (for example agentview).",
    )
    parser.add_argument("--pre-roll", type=_nonnegative_number, default=0.25, help="Context seconds before a segment.")
    parser.add_argument("--post-roll", type=_nonnegative_number, default=0.35, help="Context seconds after a segment.")
    parser.add_argument(
        "--subtitle-position",
        choices=("auto", "top", "bottom"),
        default="auto",
        help="Auto samples the clip and uses the visually quieter edge.",
    )
    parser.add_argument("--font", default="DejaVu Sans", help="Font family available to FFmpeg/libass.")
    parser.add_argument(
        "--scale",
        type=_positive_number,
        default=1.0,
        help="Output resolution multiplier; use 4 for 128x128 LIBERO videos to produce 512x512 clips.",
    )
    parser.add_argument(
        "--scale-filter",
        choices=("neighbor", "lanczos", "bicubic"),
        default="lanczos",
        help="Upscaling filter: neighbor preserves exact source pixels; lanczos is smoother.",
    )
    parser.add_argument("--ffmpeg", help="FFmpeg executable; defaults to PATH or the imageio-ffmpeg binary.")
    parser.add_argument("--ffprobe", help="Optional ffprobe executable; imageio-ffmpeg is used when omitted.")
    parser.add_argument("--codec", default="libx264", help="FFmpeg video encoder.")
    parser.add_argument(
        "--pixel-format",
        choices=("yuv420p", "yuv444p"),
        default="yuv420p",
        help="Output pixel format. yuv420p is compatible with phones, browsers, and hardware decoders.",
    )
    parser.add_argument("--crf", type=int, default=12, help="Encoder CRF (lower is higher quality).")
    parser.add_argument("--preset", default="slow", help="Encoder preset.")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing output clips.")
    parser.add_argument(
        "--dry-run", action="store_true", help="Select clips and write no files; FFmpeg is not required."
    )
    parser.add_argument(
        "--strict", action="store_true", help="Fail instead of warning when an annotation has no video."
    )
    return parser.parse_args(argv)


def _read_json(path: Path) -> object:
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def _annotation_payload(value: object) -> dict | None:
    if not isinstance(value, dict):
        return None
    nested = value.get("annotation")
    if isinstance(nested, dict) and isinstance(nested.get("segments"), list):
        return nested
    return value if isinstance(value.get("segments"), list) else None


def _episode_from_payload(payload: dict, *, key: str, source_path: Path, relative_stem: Path) -> Episode:
    fps = float(payload.get("fps", 0))
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError(f"{source_path}: missing/invalid fps")
    total_frames_value = payload.get("total_frames", payload.get("all_frames"))
    total_frames = int(total_frames_value) if total_frames_value is not None else None
    episode_id = str(payload.get("episode_id", key)).strip() or key
    segments = tuple(segment for segment in payload["segments"] if isinstance(segment, dict))
    return Episode(
        key=key,
        episode_id=episode_id,
        source_path=source_path,
        relative_stem=relative_stem,
        source_task=str(payload.get("source_task", "")).strip(),
        fps=fps,
        total_frames=total_frames,
        status=str(payload.get("annotation_status", "")).strip().lower(),
        segments=segments,
    )


def load_episodes(annotation_path: Path) -> list[Episode]:
    """Load direct, wrapped, list, and merged-dict annotation layouts."""
    annotation_path = annotation_path.expanduser().resolve()
    if not annotation_path.exists():
        raise FileNotFoundError(f"Annotation path does not exist: {annotation_path}")
    files = [annotation_path] if annotation_path.is_file() else sorted(annotation_path.rglob("*.json"))
    root = annotation_path.parent if annotation_path.is_file() else annotation_path
    episodes: list[Episode] = []
    errors: list[str] = []
    for source_path in files:
        try:
            document = _read_json(source_path)
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"{source_path}: {exc}")
            continue
        direct = _annotation_payload(document)
        relative_stem = source_path.relative_to(root).with_suffix("")
        try:
            if direct is not None:
                episodes.append(
                    _episode_from_payload(
                        direct, key=source_path.stem, source_path=source_path, relative_stem=relative_stem
                    )
                )
                continue
            items = (
                list(document.items())
                if isinstance(document, dict)
                else list(enumerate(document))
                if isinstance(document, list)
                else []
            )
            for item_key, value in items:
                payload = _annotation_payload(value)
                if payload is None:
                    continue
                key = str(item_key)
                merged_stem = Path(f"episode_{int(key):06d}") if key.isdigit() else Path(key)
                episodes.append(
                    _episode_from_payload(payload, key=key, source_path=source_path, relative_stem=merged_stem)
                )
        except (KeyError, TypeError, ValueError) as exc:
            errors.append(f"{source_path}: {exc}")
    if not episodes:
        detail = f" First errors: {'; '.join(errors[:3])}" if errors else ""
        raise ValueError(f"No annotation episodes found under {annotation_path}.{detail}")
    return episodes


def _safe_float(value: object, default: float) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if math.isfinite(result) else default


def _safe_component(value: str) -> str:
    clean = re.sub(r"[^a-zA-Z0-9._-]+", "_", value.strip()).strip("._-")
    return clean[:100] or "unknown"


def segment_candidate(episode: Episode, index: int, segment: dict, video_path: Path) -> Candidate | None:
    skill = str(segment.get("skill", segment.get("primary_action_verb", ""))).strip().lower()
    instruction = str(segment.get("local_instruction", segment.get("task", ""))).strip()
    if not skill or not instruction:
        return None
    try:
        start = int(segment["start_frame"])
        end = int(segment["end_frame"])
    except (KeyError, TypeError, ValueError):
        return None
    if start < 0 or end < start or (episode.total_frames is not None and end >= episode.total_frames):
        return None
    return Candidate(
        episode=episode,
        segment_index=index,
        skill=skill,
        instruction=instruction,
        start_frame=start,
        end_frame=end,
        confidence=_safe_float(segment.get("confidence"), 0.5),
        needs_review=bool(segment.get("needs_review", False)),
        video_path=video_path,
    )


class VideoResolver:
    def __init__(self, root: Path, mapping_path: Path | None = None, camera: str | None = None):
        self.root = root.expanduser().resolve()
        if not self.root.exists():
            raise FileNotFoundError(f"Video root does not exist: {self.root}")
        self.camera = camera.casefold() if camera else None
        self.videos = sorted(
            path.resolve() for path in self.root.rglob("*") if path.is_file() and path.suffix.lower() in VIDEO_SUFFIXES
        )
        if not self.videos:
            raise ValueError(f"No videos found under {self.root}")
        self.by_stem: dict[str, list[Path]] = defaultdict(list)
        self.by_relative: dict[str, list[Path]] = defaultdict(list)
        for video in self.videos:
            self.by_stem[video.stem.casefold()].append(video)
            self.by_relative[video.relative_to(self.root).with_suffix("").as_posix().casefold()].append(video)
        self.mapping: dict[str, Path] = {}
        if mapping_path:
            raw = _read_json(mapping_path.expanduser())
            if not isinstance(raw, dict):
                raise ValueError("--video-map must contain a JSON object")
            for key, value in raw.items():
                path = Path(str(value)).expanduser()
                if not path.is_absolute():
                    path = self.root / path
                self.mapping[str(key).casefold()] = path.resolve()

    def _mapped(self, episode: Episode) -> Path | None:
        keys = (
            episode.episode_id,
            episode.key,
            episode.relative_stem.as_posix(),
            str(episode.source_path),
        )
        for key in keys:
            path = self.mapping.get(key.casefold())
            if path is not None:
                if not path.is_file():
                    raise FileNotFoundError(f"Mapped video does not exist for {key!r}: {path}")
                return path
        return None

    def resolve(self, episode: Episode) -> Path:
        mapped = self._mapped(episode)
        if mapped is not None:
            return mapped
        relative = episode.relative_stem.as_posix().casefold()
        matches = list(self.by_relative.get(relative, ()))
        if not matches:
            # An explicit episode id is safe across layouts because it is expected to
            # be globally unique. A generic demo_N basename is only safe for merged or
            # flat annotations; for suite/task/demo_N annotations it would silently
            # cross-match the same demo number from another task.
            stems = {episode.episode_id.casefold()}
            if len(episode.relative_stem.parts) == 1:
                stems.update({episode.relative_stem.name.casefold(), episode.key.casefold()})
            if len(episode.relative_stem.parts) == 1 and episode.key.isdigit():
                number = int(episode.key)
                stems.update({f"episode_{number:06d}", f"episode_{number}", f"demo_{number}"})
            matches = sorted({path for stem in stems for path in self.by_stem.get(stem, ())})
        if self.camera and len(matches) > 1:
            camera_matches = [path for path in matches if self.camera in path.as_posix().casefold()]
            if camera_matches:
                matches = camera_matches
        if len(matches) > 1:
            hint_tokens = {
                token
                for token in re.split(r"[^a-z0-9]+", (relative + " " + episode.source_task).casefold())
                if len(token) >= 3
            }
            scored = []
            for path in matches:
                tokens = set(re.split(r"[^a-z0-9]+", path.relative_to(self.root).as_posix().casefold()))
                scored.append((len(hint_tokens & tokens), path))
            best_score = max(score for score, _ in scored)
            matches = [path for score, path in scored if score == best_score]
        if len(matches) == 1:
            return matches[0]
        if not matches:
            raise FileNotFoundError(
                f"no video matched episode={episode.episode_id!r}, annotation={episode.relative_stem}"
            )
        examples = ", ".join(str(path.relative_to(self.root)) for path in matches[:4])
        raise ValueError(
            f"ambiguous videos for episode={episode.episode_id!r}: {examples}; use --camera or --video-map"
        )


def collect_candidates(
    episodes: list[Episode], resolver: VideoResolver, *, strict: bool
) -> tuple[list[Candidate], list[str]]:
    candidates: list[Candidate] = []
    warnings: list[str] = []
    for episode in episodes:
        try:
            video = resolver.resolve(episode)
        except (FileNotFoundError, ValueError) as exc:
            if strict:
                raise
            warnings.append(str(exc))
            continue
        for index, segment in enumerate(episode.segments):
            candidate = segment_candidate(episode, index, segment, video)
            if candidate is not None:
                candidates.append(candidate)
    return candidates, warnings


def select_typical(candidates: list[Candidate], per_skill: int) -> dict[str, list[Candidate]]:
    """Select reviewed, confident, median-duration and instruction-diverse examples."""
    grouped: dict[str, list[Candidate]] = defaultdict(list)
    for candidate in candidates:
        grouped[candidate.skill].append(candidate)
    selected: dict[str, list[Candidate]] = {}
    for skill, items in sorted(grouped.items()):
        median_frames = statistics.median(item.frame_count for item in items)

        def rank(item: Candidate, typical_frames: float = median_frames) -> tuple[float, float, float, float, str, int]:
            duration_distance = abs(math.log(max(item.frame_count, 1) / max(typical_frames, 1)))
            approved = 1.0 if item.episode.status == "approved" else 0.0
            reviewed = 0.0 if item.needs_review else 1.0
            return (
                -reviewed,
                -approved,
                -item.confidence,
                duration_distance,
                item.episode.episode_id,
                item.segment_index,
            )

        ranked = sorted(items, key=rank)
        picks: list[Candidate] = []
        used_episodes: set[str] = set()
        used_instructions: set[str] = set()
        # First maximize both episode and instruction diversity, then relax instruction diversity.
        for require_new_instruction in (True, False):
            for item in ranked:
                if len(picks) >= per_skill:
                    break
                instruction_key = " ".join(item.instruction.casefold().split())
                if item.episode.episode_id in used_episodes:
                    continue
                if require_new_instruction and instruction_key in used_instructions:
                    continue
                picks.append(item)
                used_episodes.add(item.episode.episode_id)
                used_instructions.add(instruction_key)
        # A dataset can have fewer episodes than requested; only then allow another segment from one episode.
        for item in ranked:
            if len(picks) >= per_skill:
                break
            if item not in picks:
                picks.append(item)
        selected[skill] = picks
    return selected


def _run_json(command: list[str]) -> dict:
    process = subprocess.run(command, check=True, capture_output=True, text=True)
    return json.loads(process.stdout)


def _ratio(value: str | None) -> float:
    if not value or value == "0/0":
        return 0.0
    numerator, denominator = value.split("/", 1)
    return float(numerator) / float(denominator)


def probe_video(path: Path, ffprobe: str | None) -> VideoInfo:
    if ffprobe is not None:
        data = _run_json(
            [
                ffprobe,
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height,avg_frame_rate,r_frame_rate,pix_fmt,duration:format=duration",
                "-of",
                "json",
                str(path),
            ]
        )
        streams = data.get("streams", [])
        if not streams:
            raise ValueError(f"No video stream: {path}")
        stream = streams[0]
        fps = _ratio(stream.get("avg_frame_rate")) or _ratio(stream.get("r_frame_rate"))
        duration_value = stream.get("duration", data.get("format", {}).get("duration"))
        duration = _safe_float(duration_value, -1.0)
        return VideoInfo(
            width=int(stream["width"]),
            height=int(stream["height"]),
            fps=fps,
            duration=duration if duration > 0 else None,
            pixel_format=stream.get("pix_fmt"),
        )
    try:
        import imageio_ffmpeg
    except ImportError as exc:
        raise FileNotFoundError("ffprobe is unavailable and imageio-ffmpeg is not installed") from exc
    reader = imageio_ffmpeg.read_frames(str(path), pix_fmt="rgb24")
    try:
        metadata = next(reader)
    finally:
        reader.close()
    width, height = metadata["size"]
    pixel_format = str(metadata.get("pix_fmt", "")).split("(", 1)[0] or None
    duration = _safe_float(metadata.get("duration"), -1.0)
    return VideoInfo(
        width=int(width),
        height=int(height),
        fps=_safe_float(metadata.get("fps"), 0.0),
        duration=duration if duration > 0 else None,
        pixel_format=pixel_format,
    )


def _region_complexity(pixels: bytes, width: int, start_row: int, end_row: int) -> float:
    values = pixels[start_row * width : end_row * width]
    if not values:
        return math.inf
    horizontal = sum(abs(values[i] - values[i - 1]) for i in range(1, len(values)) if i % width)
    vertical = sum(abs(values[i] - values[i - width]) for i in range(width, len(values)))
    return (horizontal + vertical) / len(values)


def choose_subtitle_position(path: Path, start: float, duration: float, ffmpeg: str, requested: str) -> str:
    if requested != "auto":
        return requested
    width = height = 64
    top_scores: list[float] = []
    bottom_scores: list[float] = []
    for fraction in (0.2, 0.5, 0.8):
        timestamp = start + max(0.0, duration * fraction)
        command = [
            ffmpeg,
            "-v",
            "error",
            "-ss",
            f"{timestamp:.6f}",
            "-i",
            str(path),
            "-frames:v",
            "1",
            "-vf",
            f"scale={width}:{height},format=gray",
            "-f",
            "rawvideo",
            "-",
        ]
        process = subprocess.run(command, check=True, capture_output=True)
        if len(process.stdout) != width * height:
            continue
        top_scores.append(_region_complexity(process.stdout, width, 0, 24))
        bottom_scores.append(_region_complexity(process.stdout, width, 40, 64))
    if not top_scores:
        return "top"
    return "top" if statistics.mean(top_scores) <= statistics.mean(bottom_scores) else "bottom"


def _display_width(value: str) -> int:
    return sum(2 if unicodedata.east_asian_width(character) in {"W", "F"} else 1 for character in value)


def wrap_subtitle(value: str, max_columns: int, max_lines: int = 3) -> list[str]:
    normalized = " ".join(value.split())
    if not normalized:
        return []
    # textwrap gives natural English boundaries.  A character fallback handles CJK and long identifiers.
    lines = textwrap.wrap(
        normalized,
        width=max_columns,
        break_long_words=False,
        break_on_hyphens=False,
        replace_whitespace=True,
    )
    expanded: list[str] = []
    for line in lines:
        if _display_width(line) <= max_columns:
            expanded.append(line)
            continue
        current = ""
        for character in line:
            if current and _display_width(current + character) > max_columns:
                expanded.append(current)
                current = character
            else:
                current += character
        if current:
            expanded.append(current)
    if len(expanded) > max_lines:
        expanded = expanded[:max_lines]
        last = expanded[-1]
        expanded[-1] = (last[:-1] if len(last) >= max_columns else last) + "…"
    return expanded


def _ass_escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace("{", "\\{").replace("}", "\\}")


def make_ass(candidate: Candidate, info: VideoInfo, duration: float, position: str, font: str) -> str:
    font_size = max(10, min(48, round(info.height * 0.052)))
    max_columns = max(18, int(info.width / max(font_size * 0.56, 1)))
    lines = wrap_subtitle(candidate.instruction, max_columns=max_columns, max_lines=3)
    label = f"SKILL: {candidate.skill.upper()}"
    text = "{\\b1\\c&H49D8FF&}" + _ass_escape(label) + "{\\r}"
    if lines:
        text += "\\N" + "\\N".join(_ass_escape(line) for line in lines)
    alignment = 8 if position == "top" else 2
    margin_v = max(8, round(info.height * 0.04))
    safe_font = font.replace(",", " ")
    return f"""[Script Info]
ScriptType: v4.00+
PlayResX: {info.width}
PlayResY: {info.height}
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Caption,{safe_font},{font_size},&H00FFFFFF,&H00FFFFFF,&H00101010,&H78000000,0,0,0,0,100,100,0,0,3,1,0,{alignment},{margin_v},{margin_v},{margin_v},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
Dialogue: 0,0:00:00.00,{ass_time(duration)},Caption,,0,0,0,,{text}
"""


def ass_time(seconds: float) -> str:
    centiseconds = max(1, round(seconds * 100))
    hours, remainder = divmod(centiseconds, 360000)
    minutes, remainder = divmod(remainder, 6000)
    whole_seconds, fraction = divmod(remainder, 100)
    return f"{hours}:{minutes:02d}:{whole_seconds:02d}.{fraction:02d}"


def clip_times(
    candidate: Candidate, pre_roll: float, post_roll: float, video_duration: float | None
) -> tuple[float, float]:
    segment_start = candidate.start_frame / candidate.episode.fps
    segment_end_exclusive = (candidate.end_frame + 1) / candidate.episode.fps
    start = max(0.0, segment_start - pre_roll)
    end = segment_end_exclusive + post_roll
    if video_duration is not None:
        end = min(end, video_duration)
    if end <= start:
        raise ValueError(f"Empty clip interval for {candidate.episode.episode_id} segment {candidate.segment_index}")
    return start, end - start


def render_clip(
    candidate: Candidate,
    output: Path,
    *,
    args: argparse.Namespace,
) -> dict:
    info = probe_video(candidate.video_path, args.ffprobe)
    output_width = max(2, round(info.width * args.scale / 2) * 2)
    output_height = max(2, round(info.height * args.scale / 2) * 2)
    output_info = VideoInfo(
        width=output_width,
        height=output_height,
        fps=info.fps,
        duration=info.duration,
        pixel_format=args.pixel_format,
    )
    start, duration = clip_times(candidate, args.pre_roll, args.post_roll, info.duration)
    if info.fps and abs(info.fps - candidate.episode.fps) > 0.05:
        print(
            f"warning: FPS differs for {candidate.video_path}: video={info.fps:.6g}, "
            f"annotation={candidate.episode.fps:.6g}; annotation time base is used",
            file=sys.stderr,
        )
    position = choose_subtitle_position(candidate.video_path, start, duration, args.ffmpeg, args.subtitle_position)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="skill_caption_") as temporary:
        subtitle_path = Path(temporary) / "caption.ass"
        subtitle_path.write_text(make_ass(candidate, output_info, duration, position, args.font), encoding="utf-8")
        video_filters = []
        if (output_width, output_height) != (info.width, info.height):
            video_filters.append(f"scale={output_width}:{output_height}:flags={args.scale_filter}")
        video_filters.append(f"subtitles={subtitle_path}")
        command = [
            args.ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            f"{start:.9f}",
            "-i",
            str(candidate.video_path),
            "-t",
            f"{duration:.9f}",
            "-map",
            "0:v:0",
            "-map",
            "0:a?",
            "-vf",
            ",".join(video_filters),
            "-c:v",
            args.codec,
            "-preset",
            args.preset,
            "-crf",
            str(args.crf),
        ]
        command.extend(["-pix_fmt", args.pixel_format])
        command.extend(["-c:a", "copy", "-map_metadata", "0", "-movflags", "+faststart"])
        command.append("-y" if args.overwrite else "-n")
        command.append(str(output))
        subprocess.run(command, check=True)
    return {
        "output": str(output),
        "source_video": str(candidate.video_path),
        "source_annotation": str(candidate.episode.source_path),
        "episode_id": candidate.episode.episode_id,
        "segment_index": candidate.segment_index,
        "skill": candidate.skill,
        "local_instruction": candidate.instruction,
        "start_frame": candidate.start_frame,
        "end_frame": candidate.end_frame,
        "annotation_fps": candidate.episode.fps,
        "clip_start_seconds": start,
        "clip_duration_seconds": duration,
        "subtitle_position": position,
        "source_video_info": asdict(info),
        "output_video_info": asdict(output_info),
        "scale": args.scale,
        "scale_filter": args.scale_filter,
    }


def output_path(root: Path, candidate: Candidate, ordinal: int) -> Path:
    skill = _safe_component(candidate.skill)
    episode = _safe_component(candidate.episode.episode_id)
    filename = f"{skill}_{ordinal:02d}_{episode}_frames_{candidate.start_frame:06d}-{candidate.end_frame:06d}.mp4"
    return root / skill / filename


def _resolve_ffmpeg(value: str | None) -> str:
    if value:
        resolved = str(Path(value).expanduser()) if Path(value).expanduser().is_file() else shutil.which(value)
        if resolved:
            return resolved
        raise FileNotFoundError(f"FFmpeg executable not found: {value!r}")
    resolved = shutil.which("ffmpeg")
    if resolved:
        return resolved
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError) as exc:
        raise FileNotFoundError("FFmpeg not found on PATH and imageio-ffmpeg is unavailable") from exc


def _resolve_ffprobe(value: str | None) -> str | None:
    if value:
        resolved = str(Path(value).expanduser()) if Path(value).expanduser().is_file() else shutil.which(value)
        if not resolved:
            raise FileNotFoundError(f"ffprobe executable not found: {value!r}")
        return resolved
    return shutil.which("ffprobe")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    episodes = load_episodes(args.annotations)
    resolver = VideoResolver(args.videos, args.video_map, args.camera)
    candidates, warnings = collect_candidates(episodes, resolver, strict=args.strict)
    for warning in warnings[:5]:
        print(f"warning: {warning}", file=sys.stderr)
    if len(warnings) > 5:
        print(f"warning: {len(warnings) - 5} additional unmatched annotations omitted", file=sys.stderr)
    requested_skills = {skill.casefold() for skill in args.skills} if args.skills else None
    if requested_skills is not None:
        candidates = [item for item in candidates if item.skill.casefold() in requested_skills]
    selected = select_typical(candidates, args.per_skill)
    if requested_skills is not None:
        missing = requested_skills - set(selected)
        if missing:
            raise ValueError(f"No usable annotated videos for requested skills: {sorted(missing)}")
    if not selected:
        raise ValueError("No usable annotated video segments found")

    total = sum(map(len, selected.values()))
    print(f"Loaded {len(episodes)} episodes; selected {total} clips across {len(selected)} skills.")
    for skill, items in selected.items():
        print(f"  {skill}: {len(items)}")
        for ordinal, item in enumerate(items, 1):
            print(
                f"    {ordinal}. {item.episode.episode_id} frames {item.start_frame}-{item.end_frame}: "
                f"{item.instruction}"
            )
    if args.dry_run:
        return 0

    args.ffmpeg = _resolve_ffmpeg(args.ffmpeg)
    args.ffprobe = _resolve_ffprobe(args.ffprobe)
    args.output = args.output.expanduser().resolve()
    manifest_path = args.output / "manifest.json"
    existing_entries: dict[str, dict] = {}
    if manifest_path.is_file() and not args.overwrite:
        try:
            previous_manifest = _read_json(manifest_path)
            if isinstance(previous_manifest, dict):
                existing_entries = {
                    str(entry.get("output")): entry
                    for entry in previous_manifest.get("clips", [])
                    if isinstance(entry, dict) and entry.get("output")
                }
        except (OSError, json.JSONDecodeError):
            print(f"warning: could not reuse existing manifest: {manifest_path}", file=sys.stderr)
    manifest_entries: list[dict] = []
    for items in selected.values():
        for ordinal, item in enumerate(items, 1):
            destination = output_path(args.output, item, ordinal)
            if destination.exists() and not args.overwrite:
                print(f"skip existing: {destination}")
                previous_entry = existing_entries.get(str(destination))
                if previous_entry is not None:
                    manifest_entries.append(previous_entry)
                continue
            print(f"render: {destination}")
            manifest_entries.append(render_clip(item, destination, args=args))
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema_version": 1,
        "selection": {
            "per_skill": args.per_skill,
            "pre_roll_seconds": args.pre_roll,
            "post_roll_seconds": args.post_roll,
            "subtitle_position": args.subtitle_position,
            "scale": args.scale,
            "scale_filter": args.scale_filter,
            "codec": args.codec,
            "crf": args.crf,
            "preset": args.preset,
        },
        "clips": manifest_entries,
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Done: recorded {len(manifest_entries)} clips; manifest={manifest_path}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, ValueError, subprocess.CalledProcessError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
