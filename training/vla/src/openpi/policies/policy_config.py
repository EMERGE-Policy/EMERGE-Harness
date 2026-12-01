from collections.abc import Sequence
import dataclasses
import json
import logging
import pathlib
from typing import Any

import jax.numpy as jnp

import openpi.models.model as _model
from openpi.models.pi0_atomic import Pi0Atomic
import openpi.policies.policy as _policy
import openpi.shared.download as download
from openpi.shared import lora_bank
from openpi.training import checkpoints as _checkpoints
from openpi.training import config as _config
import openpi.transforms as transforms


@dataclasses.dataclass
class PolicyConfig:
    model: _model.BaseModel
    norm_stats: dict[str, transforms.NormStats]

    input_layers: Sequence[transforms.DataTransformFn]
    output_layers: Sequence[transforms.DataTransformFn]

    model_type: _model.ModelType = _model.ModelType.PI0
    default_prompt: str | None = None
    sample_kwargs: dict[str, Any] | None = None


def create_trained_policy(
    train_config: _config.TrainConfig,
    checkpoint_dir: pathlib.Path | str,
    *,
    repack_transforms: transforms.Group | None = None,
    sample_kwargs: dict[str, Any] | None = None,
    default_prompt: str | None = None,
    norm_stats: dict[str, transforms.NormStats] | None = None,
    pytorch_device: str | None = None,
) -> _policy.Policy | _policy.ReasoningPolicy:
    """Create a policy from a trained checkpoint.

    Args:
        train_config: The training config to use to create the model.
        checkpoint_dir: The directory to load the model from.
        repack_transforms: Optional transforms that will be applied before any other transforms.
        sample_kwargs: The kwargs to pass to the `sample_actions` method. If not provided, the default
            kwargs will be used.
        default_prompt: The default prompt to use for the policy. Will inject the prompt into the input
            data if it doesn't already exist.
        norm_stats: The norm stats to use for the policy. If not provided, the norm stats will be loaded
            from the checkpoint directory.
    """
    repack_transforms = repack_transforms or transforms.Group()
    checkpoint_dir = download.maybe_download(str(checkpoint_dir))

    manifest_path = checkpoint_dir / "expert_manifest.json"
    skill_to_adapter: dict[str, int] | None = None
    manifest: dict[str, Any] | None = None
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        skill_to_adapter = lora_bank.validate_manifest(manifest)
        train_config = lora_bank.configure_bank_model(train_config, manifest)
        asset_id = lora_bank.resolve_asset_id(checkpoint_dir, manifest.get("asset_id"))
        # Resolve assets before constructing any transforms: never silently use
        # the template config's dataset stats for a different custom bank.
        train_config = dataclasses.replace(
            train_config,
            data=dataclasses.replace(
                train_config.data,
                assets=_config.AssetsConfig(assets_dir=str(checkpoint_dir / "assets"), asset_id=asset_id),
            ),
        )
    elif getattr(train_config.model, "lora_bank_size", None) is not None:
        raise FileNotFoundError(f"LoRA bank config requires a manifest at {manifest_path}")

    logging.info("Loading model...")
    model = train_config.model.load(_model.restore_params(checkpoint_dir / "params", dtype=jnp.bfloat16))

    data_config = train_config.data.create(train_config.assets_dirs, train_config.model)
    if norm_stats is None:
        # We are loading the norm stats from the checkpoint instead of the config assets dir to make sure
        # that the policy is using the same normalization stats as the original training process.
        if data_config.asset_id is None:
            raise ValueError("Asset id is required to load norm stats.")
        try:
            norm_stats = _checkpoints.load_norm_stats(checkpoint_dir / "assets", data_config.asset_id)
        except FileNotFoundError:
            # Base checkpoints are environment-agnostic and therefore do not carry
            # task-specific normalization assets. In that case, use the assets
            # explicitly supplied by the evaluation config.
            if data_config.norm_stats is None:
                raise
            logging.info("Checkpoint has no norm stats; using the evaluation config assets")
            norm_stats = data_config.norm_stats
    policy_kwargs = {
        "transforms": [
            *repack_transforms.inputs,
            transforms.InjectDefaultPrompt(default_prompt),
            *data_config.data_transforms.inputs,
            transforms.Normalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
            *data_config.model_transforms.inputs,
        ],
        "output_transforms": [
            *data_config.model_transforms.outputs,
            transforms.Unnormalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
            *data_config.data_transforms.outputs,
            *repack_transforms.outputs,
        ],
        "sample_kwargs": sample_kwargs,
        "metadata": {
            **(train_config.policy_metadata or {}),
            **({"lora_bank": manifest} if manifest is not None else {}),
        },
    }
    if isinstance(model, Pi0Atomic):
        return _policy.ReasoningPolicy(model, use_ref_img=False, initial_scene_plan="", **policy_kwargs)
    return _policy.Policy(model, skill_to_adapter=skill_to_adapter, **policy_kwargs)
