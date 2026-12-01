"""Prepare annotations only; never rewrite RoboDojo parquet/video data."""

import argparse
from collections import Counter
import json
from pathlib import Path

from openpi.training.robodojo_annotations import prepare_episode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episodes", type=int, nargs="+")
    parser.add_argument("--allow-pending-validation", action="store_true")
    parser.add_argument(
        "--allow-review-flags",
        action="store_true",
        help="Keep segments marked needs_review after an external audit; overlap and invalid episodes remain excluded",
    )
    args = parser.parse_args()
    report_path = args.output.with_suffix(".report.json")
    if args.output.exists() or report_path.exists():
        raise FileExistsError("Output/report already exists; choose a new path to preserve existing data")
    results, counts, frame_counts, excluded = {}, Counter(), Counter(), Counter()
    episode_review_flags_ignored = 0
    segment_review_flags_ignored = 0
    paths = sorted(args.annotations_dir.glob("task_*/runs/*/episode_*.json"))
    if not paths:
        raise ValueError("No task_*/runs/*/episode_*.json files found")
    for path in paths:
        document = json.loads(path.read_text())
        ep = document["episode_index"]
        if args.episodes is not None and ep not in args.episodes:
            continue
        if str(ep) in results:
            raise ValueError(f"Multiple runs for episode {ep}; choose one annotation run before preparation")
        if document.get("validation", {}).get("requires_human_review") is True:
            episode_review_flags_ignored += 1
        if args.allow_review_flags:
            segment_review_flags_ignored += sum(
                segment.get("needs_review") is not False
                for segment in document.get("annotation", {}).get("segments", [])
            )
        result, dropped = prepare_episode(
            document,
            allow_pending_validation=args.allow_pending_validation,
            allow_review_flags=args.allow_review_flags,
        )
        results[str(ep)] = result
        excluded.update(dropped)
        for segment in result["segments"]:
            counts[f"{segment['primary_action_verb']}:{segment['actor']}"] += 1
            frame_counts[f"{segment['primary_action_verb']}:{segment['actor']}"] += (
                segment["end_frame"] - segment["start_frame"] + 1
            )
    if args.episodes is not None and set(args.episodes) != {int(ep) for ep in results}:
        raise ValueError("Some requested episodes have no annotations")
    report = {
        "episodes": len(results),
        "episodes_with_training_segments": sum(bool(ep["segments"]) for ep in results.values()),
        "skill_actor_segments": dict(counts),
        "skill_actor_frames": dict(frame_counts),
        "excluded_segments": dict(excluded),
        "episode_review_flags_ignored": episode_review_flags_ignored,
        "segment_review_flags_ignored": segment_review_flags_ignored,
    }
    print(json.dumps(report, indent=2))
    if not counts:
        raise ValueError("No approved segments remain. Pending data requires explicit --allow-pending-validation")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    with report_path.open("x") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
