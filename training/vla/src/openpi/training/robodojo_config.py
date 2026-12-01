"""Opt-in RoboDojo configurations; no changes to LIBERO templates."""

import dataclasses

from openpi import transforms
from openpi.policies.robodojo_policy import CAMERAS
from openpi.policies.robodojo_policy import RoboDojoInputs
from openpi.policies.robodojo_policy import RoboDojoOutputs
from openpi.training import config


@dataclasses.dataclass(frozen=True)
class RoboDojoDataConfig(config.DataConfig):
    annotation_json_path: str | None = None
    skill: str = "all"
    allow_pending_validation: bool = False


@dataclasses.dataclass(frozen=True)
class LeRobotRoboDojoDataConfig(config.DataConfigFactory):
    def create(self, assets_dirs, model_config):
        from openpi.models.model import ModelType

        if model_config.model_type != ModelType.PI05:
            raise ValueError("RoboDojo entry currently supports JAX pi0.5 only")
        mapping = {
            "observation/state": "observation.state",
            "actions": "action",
            "prompt": "prompt",
            "actor": "actor",
            **{f"observation/{camera}": f"observation.images.{camera}" for camera in CAMERAS},
        }
        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=transforms.Group(inputs=[transforms.RepackTransform(mapping)]),
            data_transforms=transforms.Group(
                inputs=[RoboDojoInputs(model_config.action_dim)], outputs=[RoboDojoOutputs()]
            ),
            model_transforms=config.ModelTransformFactory()(model_config),
        )
