"""Standard LeRobot dataset wrapper filtered by externally annotated skill segments."""

from collections.abc import Sequence
import json
import logging
import math
from pathlib import Path

from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
import torch


def _as_int(value) -> int:
    return int(value.item()) if hasattr(value, "item") else int(value)


def _segments_for_frame(segments: list[dict], frame: int, episode_id: int) -> list[dict]:
    """Return every segment containing a frame, including shared boundary frames."""
    matches = []
    for segment in segments:
        end_frame = _as_int(segment["end_frame"])
        if end_frame == -1:
            end_frame = int(1e9)
        if _as_int(segment["start_frame"]) <= frame <= end_frame:
            matches.append(segment)
    if not matches:
        raise ValueError(f"No annotation segment found for episode {episode_id}, frame {frame}")
    return matches


def _segments_for_annotated_frame(annotation: dict, frame: int, episode_id: int) -> list[dict]:
    """Skip only explicitly declared unlabelled frames; keep legacy missing-frame errors."""
    excluded = any(
        _as_int(interval["start_frame"]) <= frame <= _as_int(interval["end_frame"])
        for interval in annotation.get("unlabelled_intervals", [])
    )
    if excluded:
        for segment in annotation["segments"]:
            end = _as_int(segment["end_frame"])
            if _as_int(segment["start_frame"]) <= frame and (end == -1 or frame <= end):
                raise ValueError(f"Labelled/unlabelled overlap for episode {episode_id}, frame {frame}")
        return []
    return _segments_for_frame(annotation["segments"], frame, episode_id)


def _pad_delta_sequence_to_segment(
    values: torch.Tensor,
    existing_padding: torch.Tensor | None,
    *,
    current_frame: int,
    delta_indices: Sequence[int],
    segment_start: int,
    segment_end: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Clamp a queried sequence to one skill segment and mark the repeated entries as padding.

    LeRobot normally clamps delta queries only at episode boundaries.  For skill
    training, a query can therefore silently read actions from the next skill.
    This function overwrites such entries with the nearest valid endpoint value:
    the first valid value before a segment start and the last valid value after a
    segment end.  The returned padding mask includes both LeRobot's original
    episode padding and the new skill-boundary padding.
    """
    if segment_start > segment_end:
        raise ValueError(f"Invalid skill segment [{segment_start}, {segment_end}]")
    if values.ndim == 0:
        raise ValueError("Delta-sequence values must have a leading time dimension")
    if values.shape[0] != len(delta_indices):
        raise ValueError(
            f"Delta-sequence length does not match delta indices: {values.shape[0]} != {len(delta_indices)}"
        )

    query_frames = [current_frame + int(delta) for delta in delta_indices]
    valid_positions = [
        position for position, query_frame in enumerate(query_frames) if segment_start <= query_frame <= segment_end
    ]
    if not valid_positions:
        raise ValueError(
            f"No queried frame lies inside skill segment [{segment_start}, {segment_end}] "
            f"for current frame {current_frame} and deltas {list(delta_indices)}"
        )

    padded_values = values.clone()
    segment_padding = torch.zeros(len(delta_indices), dtype=torch.bool, device=values.device)
    for position, query_frame in enumerate(query_frames):
        if segment_start <= query_frame <= segment_end:
            continue
        segment_padding[position] = True
        endpoint = segment_start if query_frame < segment_start else segment_end
        source_position = min(valid_positions, key=lambda candidate: abs(query_frames[candidate] - endpoint))
        padded_values[position] = values[source_position]

    if existing_padding is None:
        combined_padding = segment_padding
    else:
        combined_padding = torch.as_tensor(existing_padding, dtype=torch.bool, device=values.device).clone()
        if combined_padding.shape != segment_padding.shape:
            raise ValueError(
                "Existing padding shape does not match delta sequence: "
                f"{tuple(combined_padding.shape)} != {tuple(segment_padding.shape)}"
            )
        combined_padding |= segment_padding
    return padded_values, combined_padding


# Backward compatibility for legacy five-bank annotations. This does not relabel
# segments: new seven-skill annotations keep push/insert as independent labels,
# so skill='pick' cannot select a push segment (and likewise for place/insert).
_LOCAL_PROMPT_SKILL_ALIASES: dict[str, frozenset[str]] = {
    "pick": frozenset({"pick", "push", "slide"}),
    "place": frozenset({"place", "insert"}),
}


def _local_instruction(segment: dict, episode_id: int) -> str:
    prompt = segment.get("local_instruction")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError(f"Missing or invalid local_instruction in episode {episode_id}: {prompt!r}")
    return prompt.strip()


def _task_instruction(annotation: dict, episode_id: int) -> str:
    prompt = annotation.get("source_task")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError(f"Missing or invalid source_task in episode {episode_id}: {prompt!r}")
    return prompt.strip()


def local_instruction_matches_skill(local_instruction: str, skill: str) -> bool:
    """Return whether a local prompt is compatible with an expert label."""
    normalized_skill = skill.strip().lower()
    allowed_verbs = _LOCAL_PROMPT_SKILL_ALIASES.get(normalized_skill, frozenset({normalized_skill}))
    normalized_instruction = local_instruction.strip().lower()
    return any(
        normalized_instruction == verb or normalized_instruction.startswith(f"{verb} ") for verb in allowed_verbs
    )


class _SubsetSafeLeRobotDataset(LeRobotDataset):
    """LeRobot v2.1 dataset with non-contiguous episode subset support."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._episode_row_bounds: dict[int, tuple[int, int]] = {}
        for row_index, episode_value in enumerate(self.hf_dataset["episode_index"]):
            episode_id = _as_int(episode_value)
            start, _ = self._episode_row_bounds.get(episode_id, (row_index, row_index))
            self._episode_row_bounds[episode_id] = (start, row_index + 1)

    def _get_query_indices(self, idx: int, ep_idx: int):
        ep_start, ep_end = self._episode_row_bounds[_as_int(ep_idx)]
        query_indices = {
            key: [max(ep_start, min(ep_end - 1, idx + delta)) for delta in delta_idx]
            for key, delta_idx in self.delta_indices.items()
        }
        padding = {
            f"{key}_is_pad": torch.BoolTensor(
                [(idx + delta < ep_start) or (idx + delta >= ep_end) for delta in delta_idx]
            )
            for key, delta_idx in self.delta_indices.items()
        }
        return query_indices, padding


class SkillFilteredLeRobotDataset:
    """Expose annotated skill rows, with delta targets padded at skill boundaries."""

    def __init__(
        self,
        repo_id: str,
        *,
        root: str | Path | None,
        episodes: list[int] | None,
        delta_timestamps: dict[str, list[float]],
        annotation_json_path: str | Path,
        skill: str,
        action_horizon: int,
        require_action_chunk_in_skill: bool,
        prompt_source: str,
        require_local_prompt_skill_match: bool,
        skill_sampling_weights: Sequence[tuple[str, float]] = (),
    ):
        if root is not None and (Path(root).expanduser() / "CONVERSION_INCOMPLETE").exists():
            raise ValueError(f"Dataset conversion is incomplete: {root}")
        self.dataset = _SubsetSafeLeRobotDataset(
            repo_id,
            root=root,
            episodes=episodes,
            delta_timestamps=delta_timestamps,
        )
        with Path(annotation_json_path).expanduser().open(encoding="utf-8") as file:
            annotations = json.load(file)

        normalized_skill = skill.strip().lower()
        if action_horizon < 1:
            raise ValueError(f"action_horizon must be positive, got {action_horizon}")
        normalized_weights: dict[str, float] = {}
        for raw_name, raw_weight in skill_sampling_weights:
            name = raw_name.strip().lower()
            weight = float(raw_weight)
            if not name:
                raise ValueError("Skill sampling weight names must not be empty")
            if name in normalized_weights:
                raise ValueError(f"Duplicate skill sampling weight: {name!r}")
            if not math.isfinite(weight) or weight <= 0.0:
                raise ValueError(f"Skill sampling weight for {name!r} must be finite and positive")
            normalized_weights[name] = weight
        if normalized_weights and normalized_skill != "all":
            raise ValueError("Per-skill sampling weights require skill='all'")
        if prompt_source not in {"local", "task"}:
            raise ValueError(f"Unsupported prompt source: {prompt_source!r}")
        rows = [
            (_as_int(episode), _as_int(frame))
            for episode, frame in zip(
                self.dataset.hf_dataset["episode_index"],
                self.dataset.hf_dataset["frame_index"],
                strict=True,
            )
        ]
        episode_first_frame: dict[int, int] = {}
        episode_last_frame: dict[int, int] = {}
        for episode_id, frame in rows:
            episode_first_frame[episode_id] = min(frame, episode_first_frame.get(episode_id, frame))
            episode_last_frame[episode_id] = max(frame, episode_last_frame.get(episode_id, -1))

        selected_rows: list[tuple[int, str, str, int, int]] = []
        missing_episodes: set[int] = set()
        boundary_padded_rows = 0
        boundary_padded_positions = 0
        overlapping_memberships = 0
        label_mismatch_dropped = 0
        prompt_alias_kept = 0
        unlabelled_rows = 0
        for dataset_index, (episode_id, frame) in enumerate(rows):
            episode_annotation = annotations.get(str(episode_id))
            if episode_annotation is None:
                missing_episodes.add(episode_id)
                continue
            matching_segments = _segments_for_annotated_frame(episode_annotation, frame, episode_id)
            if not matching_segments:
                unlabelled_rows += 1
                continue
            overlapping_memberships += max(0, len(matching_segments) - 1)
            for segment in matching_segments:
                segment_skill = str(segment["primary_action_verb"]).strip().lower()
                if normalized_skill not in ("all", segment_skill):
                    continue
                if normalized_weights and segment_skill not in normalized_weights:
                    continue
                local_instruction = _local_instruction(segment, episode_id)
                exact_prompt_match = local_instruction.lower().startswith(f"{segment_skill} ")
                if require_local_prompt_skill_match and not local_instruction_matches_skill(
                    local_instruction, segment_skill
                ):
                    label_mismatch_dropped += 1
                    continue

                segment_start = max(_as_int(segment["start_frame"]), episode_first_frame[episode_id])
                segment_end = _as_int(segment["end_frame"])
                if segment_end == -1:
                    segment_end = episode_last_frame[episode_id]
                segment_end = min(segment_end, episode_last_frame[episode_id])
                if segment_start > segment_end:
                    raise ValueError(
                        f"Empty annotation segment for episode {episode_id}: [{segment_start}, {segment_end}]"
                    )

                if require_action_chunk_in_skill:
                    padded_positions = sum(
                        (frame + int(delta) < segment_start) or (frame + int(delta) > segment_end)
                        for deltas in self.dataset.delta_indices.values()
                        for delta in deltas
                    )
                    if padded_positions:
                        boundary_padded_rows += 1
                        boundary_padded_positions += padded_positions
                if require_local_prompt_skill_match and not exact_prompt_match:
                    prompt_alias_kept += 1
                prompt = (
                    local_instruction
                    if prompt_source == "local"
                    else _task_instruction(episode_annotation, episode_id)
                )
                selected_rows.append((dataset_index, prompt, segment_skill, segment_start, segment_end))

        if missing_episodes:
            preview = ", ".join(str(ep) for ep in sorted(missing_episodes)[:10])
            raise ValueError(f"Annotations missing for {len(missing_episodes)} loaded episodes: {preview}")
        if not selected_rows:
            raise ValueError(f"No rows remain after filtering for skill {normalized_skill!r}")
        logging.info("Skipped %d explicitly unlabelled rows (original frame indices preserved)", unlabelled_rows)

        available_counts: dict[str, int] = {}
        for _, _, segment_skill, _, _ in selected_rows:
            available_counts[segment_skill] = available_counts.get(segment_skill, 0) + 1

        if normalized_weights:
            missing_skills = sorted(set(normalized_weights) - set(available_counts))
            if missing_skills:
                raise ValueError("No rows remain for weighted skill(s): " + ", ".join(missing_skills))
            weight_sum = sum(normalized_weights.values())
            weights = {name: value / weight_sum for name, value in normalized_weights.items()}
            target_length = max(math.ceil(available_counts[name] / weight) for name, weight in weights.items())
            rows_by_skill: dict[str, list[tuple[int, str, str, int, int]]] = {name: [] for name in weights}
            for row in selected_rows:
                rows_by_skill[row[2]].append(row)

            balanced_rows: list[tuple[int, str, str, int, int]] = []
            virtual_counts: dict[str, int] = {}
            for name, weight in weights.items():
                source_rows = rows_by_skill[name]
                count = max(len(source_rows), math.ceil(target_length * weight))
                virtual_counts[name] = count
                balanced_rows.extend(source_rows[index % len(source_rows)] for index in range(count))
            selected_rows = balanced_rows
            logging.info(
                "Balanced all-skill sampling: available=%s, virtual=%s, requested_weights=%s",
                available_counts,
                virtual_counts,
                normalized_weights,
            )

        self.indices = [row[0] for row in selected_rows]
        self.prompts = [row[1] for row in selected_rows]
        self.segment_bounds = [(row[3], row[4]) for row in selected_rows]
        self.pad_delta_sequences_to_skill = require_action_chunk_in_skill
        logging.info(
            "Standard skill filter %r selected %d segment rows from %d dataset rows across %d episodes; "
            "available skill counts=%s; kept %d prompt-alias rows; %d rows (%d delta positions) "
            "use endpoint padding; retained %d shared-boundary memberships; dropped %d label-mismatch rows",
            normalized_skill,
            len(self.indices),
            len(rows),
            len(episode_last_frame),
            available_counts,
            prompt_alias_kept,
            boundary_padded_rows,
            boundary_padded_positions,
            overlapping_memberships,
            label_mismatch_dropped,
        )

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> dict:
        item = dict(self.dataset[self.indices[index]])
        if self.pad_delta_sequences_to_skill:
            current_frame = _as_int(item["frame_index"])
            segment_start, segment_end = self.segment_bounds[index]
            for key, delta_indices in self.dataset.delta_indices.items():
                if key not in item:
                    raise KeyError(f"Queried delta key {key!r} is missing from LeRobot item")
                padding_key = f"{key}_is_pad"
                item[key], item[padding_key] = _pad_delta_sequence_to_segment(
                    item[key],
                    item.get(padding_key),
                    current_frame=current_frame,
                    delta_indices=delta_indices,
                    segment_start=segment_start,
                    segment_end=segment_end,
                )
        item["prompt"] = self.prompts[index]
        return item
