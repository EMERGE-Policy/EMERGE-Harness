"""RoboDojo joint-space contract, shared by training and policy inference.

This adapter does not send robot commands. A RoboDojo executor must enforce
the actor mask after denormalization and implement non-acting-arm hold.
"""

import dataclasses

import numpy as np

from openpi import transforms
from openpi.policies.libero_policy import _parse_image

CAMERAS = {
    "cam_high": "base_0_rgb",
    "cam_left_wrist": "left_wrist_0_rgb",
    "cam_right_wrist": "right_wrist_0_rgb",
}


def actor_mask(actor: str, action_dim: int = 14) -> np.ndarray:
    if actor not in ("left", "right", "both"):
        raise ValueError(f"RoboDojo requires actor=left/right/both, got {actor!r}")
    if action_dim < 14:
        raise ValueError("RoboDojo requires at least 14 action dimensions")
    mask = np.zeros(action_dim, dtype=bool)
    if actor in ("left", "both"):
        mask[:7] = True
    if actor in ("right", "both"):
        mask[7:14] = True
    return mask


def build_actor_prompt(instruction: str, actor: str) -> str:
    actor_mask(actor)
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("RoboDojo requires a nonempty local instruction")
    arm = "both arms" if actor == "both" else f"{actor} arm"
    return f"Acting arm: {arm}.\nTask: {instruction.strip()}"


@dataclasses.dataclass(frozen=True)
class RoboDojoInputs(transforms.DataTransformFn):
    action_dim: int = 32

    def __call__(self, data: dict) -> dict:
        state = np.asarray(data["observation/state"], dtype=np.float32)
        if state.shape != (14,) or not np.isfinite(state).all():
            raise ValueError(f"Expected finite RoboDojo state (14,), got {state.shape}")
        mask = actor_mask(data["actor"], self.action_dim)
        result = {
            "state": state,
            "image": {slot: _parse_image(data[f"observation/{camera}"]) for camera, slot in CAMERAS.items()},
            "image_mask": dict.fromkeys(CAMERAS.values(), np.True_),
            "prompt": build_actor_prompt(data["prompt"], data["actor"]),
        }
        if "actions" in data:
            actions = np.asarray(data["actions"], dtype=np.float32)
            if actions.ndim != 2 or actions.shape[-1] != 14 or not np.isfinite(actions).all():
                raise ValueError("Expected finite RoboDojo actions (horizon, 14)")
            result["actions"] = actions
            result["action_loss_mask"] = np.broadcast_to(mask, (len(actions), self.action_dim)).copy()
        return result


@dataclasses.dataclass(frozen=True)
class RoboDojoOutputs(transforms.DataTransformFn):
    def __call__(self, data: dict) -> dict:
        return {**data, "actions": np.asarray(data["actions"])[..., :14]}
