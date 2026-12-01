"""Local-only RoboDojo skill rows with actor supervision and segment-end padding."""

from collections import Counter
import json
import logging
from pathlib import Path

import numpy as np

from openpi.policies.robodojo_policy import CAMERAS
from openpi.policies.robodojo_policy import actor_mask
from openpi.training.robodojo_annotations import validate_episode
from openpi.training.skill_filtered_dataset import _as_int
from openpi.training.skill_filtered_dataset import _pad_delta_sequence_to_segment
from openpi.training.skill_filtered_dataset import _SubsetSafeLeRobotDataset


class RoboDojoDataset:
    def __init__(
        self,
        repo_id,
        *,
        root,
        episodes,
        annotation_json_path,
        skill="all",
        action_horizon=10,
        allow_pending_validation=False,
    ):
        if root is None or annotation_json_path is None:
            raise ValueError("RoboDojo requires a local dataset root and prepared annotations")
        root = Path(root).expanduser().resolve()
        for name in ("info.json", "episodes.jsonl", "tasks.jsonl", "episodes_stats.jsonl"):
            if not (root / "meta" / name).is_file():
                raise FileNotFoundError(f"Missing local metadata: {root / 'meta' / name}")
        info = json.loads((root / "meta/info.json").read_text())
        if info.get("codebase_version") != "v2.1":
            raise ValueError("This entry requires LeRobot v2.1 data")
        for key in ("action", "observation.state"):
            if info["features"][key]["shape"] != [14]:
                raise ValueError(f"Expected {key} shape [14]")
        for camera in CAMERAS:
            if f"observation.images.{camera}" not in info["features"]:
                raise ValueError(f"Missing camera {camera}")
        if action_horizon < 1:
            raise ValueError("action_horizon must be positive")
        self.horizon = action_horizon
        self.fps = info["fps"]
        if self.fps <= 0:
            raise ValueError("fps must be positive")
        metadata = {
            int(row["episode_index"]): row
            for row in (
                json.loads(line) for line in (root / "meta/episodes.jsonl").read_text().splitlines() if line.strip()
            )
        }
        requested = list(range(info["total_episodes"])) if episodes is None else list(episodes)
        if not requested or len(set(requested)) != len(requested):
            raise ValueError("Episode selection must be nonempty and unique")
        annotations = json.loads(Path(annotation_json_path).read_text())
        for ep in requested:
            if ep not in metadata or str(ep) not in annotations:
                raise ValueError(f"Episode {ep} missing metadata or annotations")
            annotation = annotations[str(ep)]
            validate_episode(annotation)
            status = annotation.get("annotation_status")
            if status not in {"validated", "approved", "human_validated"} and not (
                status == "pending_validation" and allow_pending_validation
            ):
                raise ValueError(f"Episode {ep} status {status!r}: pending data needs explicit opt-in")
            if annotation["total_frames"] != metadata[ep]["length"] or annotation["fps"] != self.fps:
                raise ValueError(f"Episode {ep} frame count/fps disagrees with dataset metadata")
            fields = {"episode_index": ep, "episode_chunk": ep // info["chunks_size"]}
            paths = [root / info["data_path"].format(**fields)] + [
                root / info["video_path"].format(**fields, video_key=f"observation.images.{cam}") for cam in CAMERAS
            ]
            for path in paths:
                if not path.is_file():
                    raise FileNotFoundError(f"Missing local file {path}; for a partial download specify --episodes")
        self.dataset = _SubsetSafeLeRobotDataset(
            repo_id,
            root=root,
            episodes=requested,
            delta_timestamps={"action": [t / self.fps for t in range(action_horizon)]},
            video_backend="pyav",
        )
        self.rows = []
        coverage = Counter()
        frame_lookup = {}
        for index, (raw_ep, raw_frame) in enumerate(
            zip(self.dataset.hf_dataset["episode_index"], self.dataset.hf_dataset["frame_index"], strict=True)
        ):
            ep, frame = _as_int(raw_ep), _as_int(raw_frame)
            if (ep, frame) in frame_lookup:
                raise ValueError(f"Duplicate frame {ep}:{frame}")
            frame_lookup[ep, frame] = index
        for ep in requested:
            for frame in range(metadata[ep]["length"]):
                if (ep, frame) not in frame_lookup:
                    raise ValueError(f"Noncontiguous frames in episode {ep}")
                if frame_lookup[ep, frame] != frame_lookup[ep, 0] + frame:
                    raise ValueError(f"Parquet rows are not in frame order in episode {ep}")
            for segment in annotations[str(ep)]["segments"]:
                if skill != "all" and segment["primary_action_verb"] != skill:
                    continue
                for frame in range(segment["start_frame"], segment["end_frame"] + 1):
                    self.rows.append((frame_lookup[ep, frame], frame, segment))
                    coverage[f"{segment['primary_action_verb']}:{segment['actor']}"] += 1
        if not self.rows:
            raise ValueError(f"No RoboDojo rows for skill {skill!r}")
        self.coverage = dict(coverage)
        logging.info("RoboDojo valid skill:actor frames: %s", self.coverage)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row_index, frame, segment = self.rows[index]
        item = dict(self.dataset[row_index])
        item["action"], item["action_is_pad"] = _pad_delta_sequence_to_segment(
            item["action"],
            item.get("action_is_pad"),
            current_frame=frame,
            delta_indices=self.dataset.delta_indices["action"],
            segment_start=segment["start_frame"],
            segment_end=segment["end_frame"],
        )
        item["actor"] = segment["actor"]
        item["prompt"] = segment["local_instruction"]
        return item

    def numeric_sample(self, index):
        """Same target padding without decoding videos, for shared normalization."""
        row_index, frame, segment = self.rows[index]
        state = np.asarray(self.dataset.hf_dataset[row_index]["observation.state"], dtype=np.float32)
        end_offset = segment["end_frame"] - frame
        actions = np.stack(
            [
                np.asarray(self.dataset.hf_dataset[row_index + min(t, end_offset)]["action"], dtype=np.float32)
                for t in range(self.horizon)
            ]
        )
        if state.shape != (14,) or actions.shape != (self.horizon, 14):
            raise ValueError("Bad RoboDojo numeric sample shape")
        if not np.isfinite(state).all() or not np.isfinite(actions).all():
            raise ValueError("Non-finite RoboDojo numeric sample")
        return state, actions, actor_mask(segment["actor"])
