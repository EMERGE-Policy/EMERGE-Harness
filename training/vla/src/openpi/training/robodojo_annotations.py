"""Conservative preparation of RoboDojo's human-reviewable episode annotations."""

from collections import Counter

from openpi.policies.robodojo_policy import actor_mask
from openpi.training.skill_taxonomy import skill_name


def validate_episode(episode: dict) -> None:
    if episode.get("frame_index_base") != 0 or episode.get("interval_convention") != "closed":
        raise ValueError("Expected zero-based, inclusive frame intervals")
    if not isinstance(episode.get("total_frames"), int) or episode["total_frames"] <= 0:
        raise ValueError("total_frames must be positive")
    if not episode.get("fps", 0) > 0:
        raise ValueError("fps must be positive")
    previous_end = -1
    for segment in sorted(episode["segments"], key=lambda s: s["start_frame"]):
        actor_mask(segment["actor"])
        skill_name(segment["primary_action_verb"])
        if not isinstance(segment.get("local_instruction"), str) or not segment["local_instruction"].strip():
            raise ValueError("Missing local_instruction")
        start, end = segment["start_frame"], segment["end_frame"]
        if not isinstance(start, int) or not isinstance(end, int) or not 0 <= start <= end < episode["total_frames"]:
            raise ValueError(f"Invalid segment bounds: {start}, {end}")
        if start <= previous_end:
            raise ValueError("Overlapping segments are not supported by the first RoboDojo training entry")
        previous_end = end


def prepare_episode(
    document: dict,
    *,
    allow_pending_validation: bool = False,
    allow_review_flags: bool = False,
) -> tuple[dict, dict]:
    source = document["annotation"]
    validation = document.get("validation", {})
    if source.get("frame_index_base") != 0 or source.get("interval_convention") != "closed":
        raise ValueError("Only zero-based inclusive RoboDojo annotations are supported")
    episode_id = document["episode_index"]
    n = source["total_frames"]
    status = source.get("annotation_status", "missing")
    # Preserve annotation status. The episode-level requires_human_review field is an
    # aggregate advisory flag: one uncertain segment can set it for the whole episode.
    # It never blanket-drops clean segments. Segment review flags remain conservative
    # by default, but an explicitly audited dataset may opt in with allow_review_flags.
    accepted_status = status in {"validated", "approved", "human_validated"} or (
        status == "pending_validation" and allow_pending_validation
    )
    excluded = Counter()
    raw_segments = source["segments"]
    overlapping = set()
    for i, segment in enumerate(raw_segments):
        start, end = segment["start_frame"], segment["end_frame"]
        if not isinstance(start, int) or not isinstance(end, int) or not 0 <= start <= end < n:
            raise ValueError(f"Invalid bounds in episode {episode_id}: {start}, {end}")
        for j in range(i):
            other = raw_segments[j]
            if max(start, other["start_frame"]) <= min(end, other["end_frame"]):
                overlapping.update((i, j))
    segments = []
    for i, segment in enumerate(raw_segments):
        if validation.get("valid") is not True:
            excluded["episode_invalid"] += 1
        elif not accepted_status:
            excluded["annotation_status"] += 1
        elif segment.get("needs_review") is not False and not allow_review_flags:
            excluded["segment_review"] += 1
        elif i in overlapping:
            excluded["overlap"] += 1
        else:
            segments.append(
                {
                    "start_frame": segment["start_frame"],
                    "end_frame": segment["end_frame"],
                    "primary_action_verb": skill_name(segment["skill"]),
                    "actor": segment["actor"],
                    "local_instruction": segment["task"].strip(),
                }
            )
    segments.sort(key=lambda s: s["start_frame"])
    unlabelled = []
    cursor = 0
    for segment in segments:
        if cursor < segment["start_frame"]:
            unlabelled.append({"start_frame": cursor, "end_frame": segment["start_frame"] - 1})
        cursor = segment["end_frame"] + 1
    if cursor < n:
        unlabelled.append({"start_frame": cursor, "end_frame": n - 1})
    episode = {
        "source_task": source["source_task"],
        "total_frames": n,
        "fps": source["fps"],
        "frame_index_base": 0,
        "interval_convention": "closed",
        "annotation_status": status,
        "segments": segments,
        "unlabelled_intervals": unlabelled,
        "source_provenance": source.get("source_provenance", {}),
    }
    validate_episode(episode)
    return episode, dict(excluded)
