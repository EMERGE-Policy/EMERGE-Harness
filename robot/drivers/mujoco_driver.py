"""Emerge BaseDriver backed by LIBERO MuJoCo / robosuite."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from loguru import logger

from robot.drivers.base_driver import BaseDriver, CancelCheck, SceneCatalog
from robot.mujoco_simulation.mujoco_actions import MujocoActionController
from robot.mujoco_simulation.mujoco_env import MujocoEnvManager
from robot.vla.mujoco_policy_executor import VLAExecutor
from robot.wam.mujoco_policy_executor import CosmosWAMExecutor


class LiberoMujocoDriver(BaseDriver):
    """Expose rule, pi0.5 VLA, and Cosmos WAM actions in LIBERO."""

    def __init__(
        self,
        gui: bool = False,
        workspace: str | Path | None = None,
        libero: dict[str, Any] | None = None,
        cameras: dict[str, dict[str, Any]] | None = None,
        motion: dict[str, Any] | None = None,
        vla: dict[str, Any] | None = None,
        wam: dict[str, Any] | None = None,
        evaluation: dict[str, Any] | None = None,
        collection: dict[str, Any] | None = None,
        profile_path: str | Path | None = None,
        **_kwargs: Any,
    ) -> None:
        if gui:
            raise ValueError(
                "libero_mujoco is an EGL offscreen driver; gui must be false"
        )
        self._evaluation_config = dict(evaluation or {})
        self._policy_backend = str(
            self._evaluation_config.get("policy_backend", "both")
        ).strip().lower()
        if self._policy_backend not in {"vla", "wam", "both"}:
            raise ValueError(
                "evaluation.policy_backend must be one of: vla, wam, both"
            )
        self._enabled_policy_backends = (
            {"vla", "wam"}
            if self._policy_backend == "both"
            else {self._policy_backend}
        )
        self._workspace = Path(workspace or Path.cwd()).expanduser().resolve()
        if profile_path is None:
            self._profile_path = (
                Path(__file__).resolve().parents[1] / "profiles/libero_mujoco.md"
            )
        else:
            configured_profile = Path(profile_path).expanduser()
            if not configured_profile.is_absolute():
                configured_profile = (
                    Path(__file__).resolve().parents[2] / configured_profile
                )
            self._profile_path = configured_profile.resolve()
        self._libero_config = dict(libero or {})
        if not self._libero_config.get("bddl_root") and not self._libero_config.get("bddl_file_name"):
            raise ValueError("Configure libero.bddl_root and libero.bddl_file_name.")
        self._camera_config = cameras
        self._motion_config = motion
        self._vla_config = dict(vla or {})
        self._wam_config = dict(wam or {})
        initial_path = Path(self._libero_config.get("bddl_file_name") or "").expanduser()
        self._bddl_root = (
            Path(self._libero_config["bddl_root"]).expanduser().resolve()
            if self._libero_config.get("bddl_root") else initial_path.resolve().parent
        )
        self._collection_config = dict(collection or {})
        self._environment = None
        self._vla = None
        self._wam = None
        self._actions = None
        self._recorder = None

    def get_profile_path(self) -> Path:
        return self._profile_path

    def load_environment(self) -> None:
        if self._evaluation_config:
            from robot.mujoco_simulation.mujuco_env_eval import MujocoEvalEnvManager

            self._environment = MujocoEvalEnvManager(
                libero_config=self._libero_config,
                camera_config=self._camera_config,
                evaluation_config=self._evaluation_config,
                workspace=self._workspace,
            )
        else:
            self._environment = MujocoEnvManager(
                libero_config=self._libero_config,
                camera_config=self._camera_config,
                workspace=self._workspace,
            )
        self._vla = (
            VLAExecutor(self._environment, config=self._vla_config)
            if "vla" in self._enabled_policy_backends
            else None
        )
        self._wam = (
            CosmosWAMExecutor(self._environment, config=self._wam_config)
            if "wam" in self._enabled_policy_backends
            else None
        )
        self._actions = MujocoActionController(
            self._environment,
            self._motion_config,
            vla_executor=self._vla,
            wam_executor=self._wam,
            enabled_policy_backends=self._enabled_policy_backends,
        )
        self._environment.create()
        self._start_collection()

    def _start_collection(self) -> None:
        if not self._collection_config.get("enabled", False):
            return
        from robot.collection.recorder import PhaseRecorder

        root = self._collection_config.get("root")
        dataset_root = (
            Path(root).expanduser().resolve()
            if root else self._workspace / ".collection" / "dataset"
        )
        self._recorder = PhaseRecorder(
            workspace=self._workspace,
            dataset_root=dataset_root,
            clip_metadata=self._clip_metadata,
            base_image_key=str(self._vla_config.get("base_image_key", "agentview_image")),
            wrist_image_key=str(
                self._vla_config.get("wrist_image_key", "robot0_eye_in_hand_image")
            ),
            prefix_ratio=float(self._collection_config.get("prefix_ratio", 0.125)),
            max_prefix_frames=int(self._collection_config.get("max_prefix_frames", 100)),
            min_vla_steps=int(self._collection_config.get("min_vla_steps", 20)),
        )
        self._environment.step_listener = self._recorder.record_step
        logger.info("Collection enabled | dataset_root={}", dataset_root)

    def _clip_metadata(self, clip) -> dict[str, Any]:
        from Emerge.utils.vla_skills import load_skill_definitions

        bddl_file = Path(self._environment._bddl_file)
        try:
            definition = load_skill_definitions(self._profile_path).get(clip.semantic_skill, {})
        except (OSError, ValueError):
            definition = {}
        return {
            "suite": bddl_file.parent.name,
            "task": bddl_file.stem,
            "source_task": self._environment.language_instruction,
            "completion": definition.get("completion", ""),
        }

    def close_collection_phase(self, reason: str = "close_phase_request") -> str | None:
        if self._recorder is None:
            return None
        return self._recorder.close_phase(reason)

    def reset_environment(self) -> None:
        self.close()
        self.load_environment()

    def get_scene_catalog(self) -> SceneCatalog:
        entries = [
            {"id": path.relative_to(self._bddl_root).as_posix(),
             "label": path.relative_to(self._bddl_root).as_posix()}
            for path in sorted(self._bddl_root.rglob("*.bddl"))
            if path.is_file() and path.resolve().is_relative_to(self._bddl_root)
        ]
        current = None
        if self._environment is not None and self._environment.is_connected():
            current = self._environment._bddl_file.relative_to(self._bddl_root).as_posix()
        return {"root": self._bddl_root.name, "current": current, "entries": entries}

    def switch_scene(self, scene_id: str) -> None:
        target = (self._bddl_root / scene_id).resolve()
        if (not target.is_relative_to(self._bddl_root)
                or target.suffix != ".bddl" or not target.is_file()):
            raise ValueError("Select a BDDL file under the configured BDDL root.")
        self.close()
        self._libero_config.update(
            bddl_root=str(self._bddl_root),
            bddl_file_name=target.relative_to(self._bddl_root).as_posix(),
        )
        self.load_environment()

    def execute_action(
        self,
        action_type: str,
        params: dict,
        *,
        cancel_check: CancelCheck | None = None,
    ) -> str:
        if self._environment is None or not self._environment.is_connected():
            return "Failed: LIBERO environment has not been loaded"
        recorder = self._recorder
        if recorder is None:
            return self._actions.execute(action_type, params, cancel_check=cancel_check)
        recorder.begin_action(action_type, params)
        try:
            return self._actions.execute(action_type, params, cancel_check=cancel_check)
        finally:
            try:
                recorder.end_action()
            except Exception:
                logger.exception("Collection failed to end the action")
            try:
                if self._environment.check_success():
                    try:
                        recorder.close_phase("success")
                    except Exception:
                        logger.exception("Collection failed to close the phase on success")
                    recorder.mark_task_success()
                elif self._environment.latest_done:
                    recorder.close_phase("environment_done")
            except Exception:
                logger.exception("Collection failed after an action")

    def get_runtime_state(self) -> dict[str, Any]:
        robot_state = self._environment.get_robot_state()
        return {
            "robots": {"libero_mujoco": robot_state},
        }

    def close(self) -> None:
        if self._recorder is not None:
            try:
                self._recorder.close_phase("driver_closed")
            except Exception:
                logger.exception("Collection failed to close the final phase")
            try:
                self._recorder.finish()
            except Exception:
                logger.exception("Collection failed to finish the rollout")
            self._recorder = None
        try:
            if self._vla is not None:
                self._vla.close()
        finally:
            try:
                if self._wam is not None:
                    self._wam.close()
            finally:
                if self._environment is not None:
                    self._environment.close()
                self._vla = self._wam = self._environment = self._actions = None
