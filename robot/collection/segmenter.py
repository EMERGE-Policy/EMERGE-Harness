"""Cut executed robot frames into one clip per VLA phase.

A phase is the run of consecutive ``vla_execute`` calls sharing the same
``skill`` and ``instruction``. Its clip is the last N attach-motion frames
before the phase (N = ceil(prefix_ratio * VLA steps)) followed by every frame
of the phase. ``set_gripper`` frames never enter a clip, and idle time between
actions produces no frames, so the pieces join directly.

Phases that are certainly not clean never reach review: a phase cut short by
a timeout, Ctrl+C, reset, step limit or another policy backend; a phase whose
VLA calls are interrupted by rule-based re-staging (the attempt before the
re-staging is a failed one, and the re-staged attempt starts a new phase); and
a phase with fewer than ``min_vla_steps`` VLA steps.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable
from uuid import uuid4

import numpy as np
from loguru import logger

ATTACH_ACTIONS = frozenset({"move_to_pose", "move_linear", "follow_arc"})
GRIPPER_ACTIONS = frozenset({"set_gripper"})
VLA_ACTION = "vla_execute"
# Close reasons meaning the phase was cut short rather than finished.
TRUNCATED_REASONS = frozenset({"driver_closed", "environment_done", "other_action", "run_interrupted"})


@dataclass(slots=True)
class Frame:
    """One executed step: the observation before the step and its action."""

    agentview_rgb: np.ndarray
    eye_in_hand_rgb: np.ndarray
    ee_pos: np.ndarray
    ee_ori: np.ndarray
    gripper_states: np.ndarray
    action: np.ndarray
    review_rgb: np.ndarray


@dataclass(slots=True)
class Clip:
    clip_id: str
    skill: str
    semantic_skill: str
    instruction: str
    frames: list[Frame]
    prefix_frames: int
    vla_call_steps: list[int]
    close_reason: str

    @property
    def vla_steps(self) -> int:
        return sum(self.vla_call_steps)


@dataclass(slots=True)
class _Phase:
    key: tuple[str, str]
    semantic_skill: str
    prefix_pool: list[Frame]
    frames: list[Frame] = field(default_factory=list)
    vla_call_steps: list[int] = field(default_factory=list)
    trailing_attach: list[Frame] = field(default_factory=list)


def instruction_matches_skill(skill: str, instruction: str) -> bool:
    """The training converter requires the instruction to start with the skill."""
    words = instruction.strip().split()
    return bool(words) and words[0].lower() == skill


class PhaseSegmenter:
    """Consume action boundaries and frames; hand each closed phase to ``sink``."""

    def __init__(
        self,
        sink: Callable[[Clip], None],
        *,
        prefix_ratio: float = 0.125,
        max_prefix_frames: int = 100,
        min_vla_steps: int = 20,
    ) -> None:
        if not 0.0 <= prefix_ratio <= 1.0:
            raise ValueError("prefix_ratio must be between 0 and 1")
        self._sink = sink
        self._prefix_ratio = float(prefix_ratio)
        self._min_vla_steps = max(1, int(min_vla_steps))
        self._attach_buffer: deque[Frame] = deque(maxlen=max(0, int(max_prefix_frames)))
        self._phase: _Phase | None = None
        self._action_kind: str | None = None
        self._vla_key: tuple[str, str] | None = None
        self._vla_semantic_skill = ""
        self._call_started = False

    def begin_action(self, action_type: str, params: dict[str, Any] | None) -> None:
        params = dict(params or {})
        if action_type == VLA_ACTION:
            self._action_kind = "vla"
            skill = str(params.get("skill", "")).strip().lower()
            instruction = str(params.get("instruction", params.get("prompt", ""))).strip()
            self._vla_key = (skill, instruction)
            self._vla_semantic_skill = (
                str(params.get("semantic_skill") or skill).strip().lower()
            )
            self._call_started = False
        elif action_type in ATTACH_ACTIONS:
            self._action_kind = "attach"
        elif action_type in GRIPPER_ACTIONS:
            self._action_kind = "gripper"
        else:
            # Another policy backend (or an unknown action) breaks continuity.
            self.close_phase("other_action")
            self._attach_buffer.clear()
            self._action_kind = "other"

    def add_frame(self, frame: Frame) -> None:
        kind = self._action_kind
        if kind == "attach":
            if self._phase is not None:
                self._phase.trailing_attach.append(frame)
            else:
                self._attach_buffer.append(frame)
        elif kind == "vla":
            self._add_vla_frame(frame)

    def end_action(self) -> None:
        self._action_kind = None
        self._vla_key = None
        self._call_started = False

    def close_phase(self, reason: str) -> Clip | None:
        """Close the open phase; hand its clip to the sink unless it is dropped."""
        phase = self._phase
        if phase is None:
            return None
        self._phase = None
        # Motion after the last VLA call belongs to whatever comes next.
        for frame in phase.trailing_attach:
            self._attach_buffer.append(frame)
        vla_steps = sum(phase.vla_call_steps)
        if vla_steps == 0:
            return None
        prefix_count = min(
            len(phase.prefix_pool), math.ceil(self._prefix_ratio * vla_steps)
        )
        prefix = phase.prefix_pool[len(phase.prefix_pool) - prefix_count:]
        skill, instruction = phase.key
        drop = self._drop_reason(reason, phase.key, vla_steps)
        if drop is not None:
            logger.info(
                "Collection dropped phase | skill={} instruction={!r} calls={} steps={} closed_by={}: {}",
                phase.key[0], phase.key[1], phase.vla_call_steps, vla_steps, reason, drop,
            )
            return None
        clip = Clip(
            clip_id=uuid4().hex,
            skill=skill,
            semantic_skill=phase.semantic_skill,
            instruction=instruction,
            frames=[*prefix, *phase.frames],
            prefix_frames=prefix_count,
            vla_call_steps=list(phase.vla_call_steps),
            close_reason=reason,
        )
        self._sink(clip)
        return clip

    def _drop_reason(self, reason: str, key: tuple[str, str], vla_steps: int) -> str | None:
        if reason in TRUNCATED_REASONS:
            return "phase was cut short"
        if reason == "restaged":
            return "a retry followed after rule-based re-staging"
        if vla_steps < self._min_vla_steps:
            return f"fewer than {self._min_vla_steps} VLA steps"
        if not instruction_matches_skill(*key):
            return "instruction must start with the skill name"
        return None

    def _add_vla_frame(self, frame: Frame) -> None:
        if not self._call_started:
            self._call_started = True
            phase = self._phase
            if phase is None or phase.key != self._vla_key or phase.trailing_attach:
                # Same skill again after rule-based re-staging means the earlier
                # attempt failed: drop it and let the re-staged attempt (with the
                # re-staging motion as its prefix) form a new phase.
                same_key_retry = phase is not None and phase.key == self._vla_key
                self.close_phase("restaged" if same_key_retry else "next_phase")
                self._phase = phase = _Phase(
                    key=self._vla_key or ("", ""),
                    semantic_skill=self._vla_semantic_skill,
                    prefix_pool=list(self._attach_buffer),
                )
                self._attach_buffer.clear()
            phase.vla_call_steps.append(0)
        assert self._phase is not None
        self._phase.frames.append(frame)
        self._phase.vla_call_steps[-1] += 1
