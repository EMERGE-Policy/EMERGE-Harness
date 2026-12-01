"""LIBERO driver glue: turn executed steps into frames and uploaded clips."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable
from uuid import uuid4

import numpy as np
from loguru import logger
from PIL import Image

from robot.collection.dataset import (
    TRAINING_IMAGE_SIZE,
    mark_rollout_failed,
    mark_rollout_success,
    start_rollout,
)
from robot.collection.queue import enqueue_clip, write_manifest
from robot.collection.segmenter import Clip, Frame, PhaseSegmenter


def _quat2axisangle(quat: Any) -> np.ndarray:
    # Same convention as LIBERO's create_dataset.py and the VLA executor.
    from robot.vla.mujoco_policy_executor import VLAExecutor

    return VLAExecutor._quat2axisangle(quat)


def _training_image(image: np.ndarray) -> np.ndarray:
    image = np.asarray(image, dtype=np.uint8)
    if image.shape[:2] == (TRAINING_IMAGE_SIZE, TRAINING_IMAGE_SIZE):
        return image.copy()
    resized = Image.fromarray(image).resize(
        (TRAINING_IMAGE_SIZE, TRAINING_IMAGE_SIZE), Image.Resampling.BOX
    )
    return np.asarray(resized, dtype=np.uint8)


class PhaseRecorder:
    """Record every executed step and upload each closed VLA phase.

    Images keep the raw observation orientation; the training converter rotates
    them itself, matching the VLA executor's input preprocessing.
    """

    def __init__(
        self,
        *,
        workspace: Path,
        dataset_root: Path,
        clip_metadata: Callable[[Clip], dict[str, Any]],
        base_image_key: str = "agentview_image",
        wrist_image_key: str = "robot0_eye_in_hand_image",
        prefix_ratio: float = 0.125,
        max_prefix_frames: int = 100,
        min_vla_steps: int = 20,
    ) -> None:
        self.workspace = Path(workspace)
        self.dataset_root = Path(dataset_root)
        self._clip_metadata = clip_metadata
        self._base_image_key = base_image_key
        self._wrist_image_key = wrist_image_key
        self._segmenter = PhaseSegmenter(
            self._upload,
            prefix_ratio=prefix_ratio,
            max_prefix_frames=max_prefix_frames,
            min_vla_steps=min_vla_steps,
        )
        self.last_uploaded: list[str] = []
        # One rollout per loaded environment; its clips count only if the task succeeds.
        self.rollout_id = uuid4().hex
        self._task_succeeded = False
        self._publication_complete = False
        start_rollout(self.dataset_root, self.rollout_id, {"workspace": str(self.workspace)})
        write_manifest(self.workspace, dataset_root=self.dataset_root, rollout_id=self.rollout_id)

    def begin_action(self, action_type: str, params: dict[str, Any] | None) -> None:
        self._segmenter.begin_action(action_type, params)

    def end_action(self) -> None:
        self._segmenter.end_action()

    def record_step(self, obs: dict[str, Any], action: np.ndarray) -> None:
        """Called by the environment after each executed step with the prior obs."""
        base = np.asarray(obs[self._base_image_key], dtype=np.uint8)
        frame = Frame(
            agentview_rgb=_training_image(base),
            eye_in_hand_rgb=_training_image(obs[self._wrist_image_key]),
            ee_pos=np.asarray(obs["robot0_eef_pos"], dtype=np.float32).reshape(3),
            ee_ori=_quat2axisangle(obs["robot0_eef_quat"]).reshape(3),
            gripper_states=np.asarray(obs["robot0_gripper_qpos"], dtype=np.float32).reshape(2),
            action=np.asarray(action, dtype=np.float32).reshape(7).copy(),
            review_rgb=base.copy(),
        )
        self._segmenter.add_frame(frame)

    def close_phase(self, reason: str) -> str | None:
        clip = self._segmenter.close_phase(reason)
        return clip.clip_id if clip is not None else None

    def mark_task_success(self) -> None:
        """Remember task success even if publication fails, and allow publication retries."""
        if self._publication_complete:
            return
        self._task_succeeded = True
        moved = mark_rollout_success(self.dataset_root, self.rollout_id)
        self._publication_complete = True
        logger.info("Collection rollout {} succeeded; {} held clip(s) kept", self.rollout_id, len(moved))

    def finish(self) -> None:
        """End the rollout: without task success, its clips are dropped."""
        if self._task_succeeded:
            self.mark_task_success()
            return
        dropped = mark_rollout_failed(self.dataset_root, self.rollout_id)
        logger.info("Collection rollout {} ended without task success; dropped {} kept clip(s)",
                    self.rollout_id, len(dropped))

    def _upload(self, clip: Clip) -> None:
        metadata = {
            **self._clip_metadata(clip),
            "dataset_root": str(self.dataset_root.resolve()),
            "rollout_id": self.rollout_id,
        }
        directory = enqueue_clip(self.workspace, clip, metadata)
        self.last_uploaded.append(clip.clip_id)
        logger.info(
            "Collection uploaded clip {} | skill={} calls={} steps={} prefix={} frames={} -> {}",
            clip.clip_id, clip.skill, len(clip.vla_call_steps), clip.vla_steps,
            clip.prefix_frames, len(clip.frames), directory,
        )
