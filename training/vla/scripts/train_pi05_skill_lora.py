"""Train a standalone pi0.5 skill LoRA from annotated LIBERO segments."""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

import flax.nnx as nnx
import numpy as np
import tqdm
import trainer as _jax_trainer

from openpi.models import pi0_config
from openpi.shared import nnx_utils
from openpi.shared import normalize
from openpi.training import config as _config
from openpi.training import data_loader as _data_loader
from openpi.training import optimizer as _optimizer
from openpi.training import utils as training_utils
from openpi.training import weight_loaders
from openpi.training.skill_taxonomy import annotation_skills
from openpi.training.skill_taxonomy import skill_name


def _remove_string_fields(data: dict) -> dict:
    """Drop prompt/task strings before accumulating numeric normalization stats."""
    return {key: value for key, value in data.items() if not np.issubdtype(np.asarray(value).dtype, np.str_)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument(
        "--skill",
        type=skill_name,
        default="pick",
        help="Atomic skill whose annotated segments will be used for this expert.",
    )
    parser.add_argument(
        "--annotations",
        type=Path,
        default=Path("data_split_json/libero_lerobot.json"),
        help="Skill annotation JSON used only to select frames for the requested skill.",
    )
    parser.add_argument(
        "--augment-dataset-root",
        type=Path,
        help="Additional local LeRobot dataset mixed with the primary replay dataset.",
    )
    parser.add_argument(
        "--augment-annotations",
        type=Path,
        help="Atomic pick annotations for --augment-dataset-root.",
    )
    parser.add_argument("--augment-repo-id", default="libero_pick_augmented")
    parser.add_argument(
        "--augment-fraction",
        type=float,
        default=0.0,
        help="Requested action-chunk sampling fraction for the augmentation dataset.",
    )
    parser.add_argument(
        "--base-checkpoint",
        default="gs://openpi-assets/checkpoints/pi05_base",
        help="Original pi0.5 base checkpoint directory or params URI.",
    )
    parser.add_argument(
        "--norm-assets",
        type=Path,
        help=(
            "Directory containing norm_stats.json or <asset-id>/norm_stats.json. "
            "Required for training; for Stage 2, pass the dense checkpoint's assets directory. "
            "Statistics generation defaults to assets/pi05_base_skill_lora/<skill> to keep shared stats unchanged."
        ),
    )
    parser.add_argument("--asset-id", default="libero_lerobot")
    parser.add_argument("--repo-id", default="libero_lerobot")
    parser.add_argument("--episodes", type=int, nargs="*")
    parser.add_argument(
        "--lora-scope",
        choices=("action-expert", "all"),
        default="action-expert",
        help="Train action-expert LoRA only, or both PaliGemma and action-expert LoRA.",
    )
    parser.add_argument(
        "--prompt-source",
        choices=("local", "task"),
        default="local",
        help="Use the current segment instruction (recommended) or the full episode task.",
    )
    parser.add_argument(
        "--allow-label-mismatch",
        action="store_true",
        help="Keep segments whose local instruction verb disagrees with the requested skill label.",
    )
    parser.add_argument("--exp-name", help="Defaults to <skill>_lora_from_pi05_base.")
    parser.add_argument("--checkpoint-base-dir", default="checkpoints")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--fsdp-devices", type=int, default=1)
    parser.add_argument("--steps", type=int, default=10_000)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--peak-lr", type=float, help="Defaults to 5e-5 for action-only or 2e-5 for all LoRA.")
    parser.add_argument("--final-lr", type=float, help="Defaults to 5e-6 for action-only or 2e-6 for all LoRA.")
    parser.add_argument("--save-interval", type=int, default=1_000)
    parser.add_argument("--log-interval", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--wandb", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--allow-cross-boundary-chunks",
        action="store_true",
        help=(
            "Ablation only: allow action targets to enter the following skill. By default, every skill row is "
            "retained and out-of-segment targets repeat the nearest valid segment endpoint."
        ),
    )
    parser.add_argument(
        "--compute-norm-stats",
        action="store_true",
        help="Compute state/action statistics on the filtered skill subset, then exit.",
    )
    parser.add_argument("--max-stats-frames", type=int, default=None)
    parser.add_argument(
        "--train-action-projections",
        action="store_true",
        help="Also update action input/output and pi0.5 time projections.",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def params_location(checkpoint: str) -> str:
    checkpoint = checkpoint.rstrip("/")
    if "://" in checkpoint:
        return checkpoint if checkpoint.endswith("/params") else f"{checkpoint}/params"
    path = Path(checkpoint).expanduser().resolve()
    params = path if path.name == "params" else path / "params"
    if not params.is_dir():
        raise FileNotFoundError(f"Checkpoint params directory not found: {params}")
    return str(params)


def validate_dataset(dataset_root: Path) -> None:
    info_path = dataset_root / "meta" / "info.json"
    if not info_path.is_file():
        raise FileNotFoundError(f"Not a LeRobot dataset root: {dataset_root}")
    with info_path.open(encoding="utf-8") as file:
        info = json.load(file)
    if "action" not in info.get("features", {}):
        raise ValueError("This standard pi0.5 path expects the LeRobot v2.1 'action' field")


def make_config(args: argparse.Namespace) -> _config.TrainConfig:
    if args.overwrite and args.resume:
        raise ValueError("--overwrite and --resume cannot be used together")
    if not 0.0 <= args.augment_fraction < 1.0:
        raise ValueError("--augment-fraction must be in [0, 1)")
    augment_paths_supplied = (
        args.augment_dataset_root is not None or args.augment_annotations is not None
    )
    if args.augment_fraction == 0.0 and augment_paths_supplied:
        raise ValueError("set --augment-fraction above zero when augmentation paths are supplied")
    if args.augment_fraction > 0.0 and (
        args.augment_dataset_root is None or args.augment_annotations is None
    ):
        raise ValueError(
            "--augment-dataset-root and --augment-annotations are required when "
            "--augment-fraction is positive"
        )
    dataset_root = args.dataset_root.expanduser().resolve()
    annotations = args.annotations.expanduser().resolve()
    if args.norm_assets is None and not args.compute_norm_stats:
        raise ValueError(
            "--norm-assets is required for training; pass the dense checkpoint's "
            "assets directory so every expert reuses the same statistics"
        )
    norm_assets = (
        args.norm_assets
        if args.norm_assets is not None
        else Path("assets/pi05_base_skill_lora") / args.skill
    ).expanduser().resolve()
    validate_dataset(dataset_root)
    if not annotations.is_file():
        raise FileNotFoundError(f"Annotation JSON not found: {annotations}")
    skills = annotation_skills(annotations)
    if args.skill not in skills:
        raise ValueError(f"Skill {args.skill!r} has no annotation data; available={skills}")
    if not args.compute_norm_stats:
        normalize.resolve_directory(norm_assets, args.asset_id)

    additional_sources: tuple[_config.SkillDatasetSource, ...] = ()
    if args.augment_fraction > 0.0:
        assert args.augment_dataset_root is not None
        assert args.augment_annotations is not None
        augment_dataset_root = args.augment_dataset_root.expanduser().resolve()
        augment_annotations = args.augment_annotations.expanduser().resolve()
        validate_dataset(augment_dataset_root)
        if not augment_annotations.is_file():
            raise FileNotFoundError(
                f"Augmentation annotation JSON not found: {augment_annotations}"
            )
        additional_sources = (
            _config.SkillDatasetSource(
                repo_id=args.augment_repo_id,
                dataset_root=str(augment_dataset_root),
                annotation_json_path=str(augment_annotations),
                weight=args.augment_fraction,
            ),
        )

    config_name = "pi05_base_skill_full_lora" if args.lora_scope == "all" else "pi05_base_skill_lora"
    base = _config.get_config(config_name)
    assert isinstance(base.model, pi0_config.Pi0Config)
    assert isinstance(base.data, _config.LeRobotSkillDataConfig)
    assert isinstance(base.data.base_config, _config.SkillFilteredDataConfig)

    skill_data = dataclasses.replace(
        base.data.base_config,
        annotation_json_path=str(annotations),
        skill=args.skill,
        require_action_chunk_in_skill=not args.allow_cross_boundary_chunks,
        prompt_source=args.prompt_source,
        require_local_prompt_skill_match=not args.allow_label_mismatch,
        primary_weight=1.0 - args.augment_fraction,
        additional_sources=additional_sources,
    )
    data = dataclasses.replace(
        base.data,
        repo_id=args.repo_id,
        dataset_root=str(dataset_root),
        episodes=None if args.episodes is None else tuple(args.episodes),
        assets=_config.AssetsConfig(assets_dir=str(norm_assets), asset_id=args.asset_id),
        base_config=skill_data,
    )
    trainable_pattern = r".*lora.*" if args.lora_scope == "all" else r".*llm.*_1.*lora.*"
    if args.train_action_projections:
        lora_pattern = "lora" if args.lora_scope == "all" else "llm.*_1.*lora"
        trainable_pattern = rf".*({lora_pattern}|action_(in|out)_proj|time_mlp_(in|out)).*"
    peak_lr = args.peak_lr if args.peak_lr is not None else (2e-5 if args.lora_scope == "all" else 5e-5)
    final_lr = args.final_lr if args.final_lr is not None else (2e-6 if args.lora_scope == "all" else 5e-6)

    return dataclasses.replace(
        base,
        exp_name=args.exp_name or f"{args.skill}_lora_from_pi05_base",
        data=data,
        weight_loader=weight_loaders.CheckpointWeightLoader(params_location(args.base_checkpoint)),
        freeze_filter=nnx.Not(nnx_utils.PathRegex(trainable_pattern)),
        initialize_moe_from_dense=False,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=min(args.warmup_steps, args.steps),
            peak_lr=peak_lr,
            decay_steps=args.steps,
            decay_lr=final_lr,
        ),
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        fsdp_devices=args.fsdp_devices,
        num_train_steps=args.steps,
        log_interval=args.log_interval,
        save_interval=args.save_interval,
        keep_period=max(args.save_interval, args.steps // 2),
        checkpoint_base_dir=args.checkpoint_base_dir,
        seed=args.seed,
        overwrite=args.overwrite,
        resume=args.resume,
        wandb_enabled=args.wandb,
        ema_decay=None,
    )


def dry_run(config: _config.TrainConfig) -> None:
    loader = _data_loader.create_data_loader(config, shuffle=False, num_batches=1)
    batch = next(iter(loader))
    print(training_utils.array_tree_to_info(batch))
    print(f"Checkpoint output directory: {config.checkpoint_dir}")


def compute_norm_stats(config: _config.TrainConfig, max_frames: int | None) -> None:
    data_config = config.data.create(config.assets_dirs, config.model)
    dataset = _data_loader.create_torch_dataset(data_config, config.model.action_horizon, config.model)
    dataset = _data_loader.TransformedDataset(
        dataset,
        [*data_config.repack_transforms.inputs, *data_config.data_transforms.inputs, _remove_string_fields],
    )
    if max_frames is not None and max_frames < len(dataset):
        num_batches = max(1, max_frames // config.batch_size)
        shuffle = True
    else:
        num_batches = max(1, len(dataset) // config.batch_size)
        shuffle = False
    loader = _data_loader.TorchDataLoader(
        dataset,
        local_batch_size=config.batch_size,
        num_workers=config.num_workers,
        shuffle=shuffle,
        num_batches=num_batches,
    )
    stats = {key: normalize.RunningStats() for key in ("state", "actions")}
    skill = config.data.base_config.skill
    for batch in tqdm.tqdm(loader, total=num_batches, desc=f"Computing {skill} norm stats"):
        for key, running_stats in stats.items():
            running_stats.update(np.asarray(batch[key]))
    output_path = Path(config.data.assets.assets_dir) / config.data.assets.asset_id
    normalize.save(output_path, {key: value.get_statistics() for key, value in stats.items()})
    print(f"Wrote {skill}-only normalization statistics to: {output_path}")


def main() -> None:
    args = parse_args()
    config = make_config(args)
    print("Model pipeline: standard Pi0Config -> Pi0 -> PaligemmaTokenizer -> Observation")
    print(f"Initialization params: {config.weight_loader.params_path}")
    print(f"Selected skill: {args.skill}")
    print(f"Dataset annotation use: {args.skill} row filtering + {args.prompt_source} prompt")
    print(f"LoRA scope: {args.lora_scope}")
    if args.augment_fraction > 0.0:
        print(
            "Dataset action-chunk mixture: "
            f"primary={1.0 - args.augment_fraction:.1%}, "
            f"augmentation={args.augment_fraction:.1%}"
        )
        assert args.augment_dataset_root is not None
        print(f"Augmentation root: {args.augment_dataset_root.expanduser().resolve()}")
    else:
        print("Dataset action-chunk mixture: primary=100.0%")
    print(f"Requested FSDP devices: {config.fsdp_devices}")
    if args.compute_norm_stats:
        compute_norm_stats(config, args.max_stats_frames)
        return
    if args.dry_run:
        dry_run(config)
        return
    _jax_trainer.main(config)


if __name__ == "__main__":
    main()
