"""Dense full-finetune pi0.5-base on balanced atomic LIBERO skill stages."""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

import trainer as _trainer

from openpi.models import pi0_config
from openpi.shared import normalize
from openpi.training import config as _config
from openpi.training import data_loader as _data_loader
from openpi.training import optimizer as _optimizer
from openpi.training import utils as training_utils
from openpi.training import weight_loaders
from openpi.training.skill_taxonomy import annotation_skills
from openpi.training.skill_taxonomy import sampling_weights
from openpi.training.skill_taxonomy import skill_name


def parse_args(*, default_skill: str = "all", default_skill_sampling: str = "balanced") -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument(
        "--annotations",
        type=Path,
        default=Path("data_split_json/libero_lerobot.json"),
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
        type=Path,
        default=Path("checkpoints/pi05_base"),
        help="Local pi05_base checkpoint directory, or its params directory.",
    )
    parser.add_argument(
        "--norm-assets",
        type=Path,
        required=True,
        help=(
            "Asset root containing norm_stats.json or <asset-id>/norm_stats.json. "
            "Use statistics generated from the exact training dataset."
        ),
    )
    parser.add_argument("--asset-id", default="libero_lerobot")
    parser.add_argument("--repo-id", default="libero_lerobot")
    parser.add_argument(
        "--skill",
        default=default_skill,
        help="Train one annotated skill, or all atomic skills together.",
    )
    parser.add_argument("--skills", nargs="+", help="Expected annotation labels; omit to infer. Not a subset filter.")
    parser.add_argument(
        "--skill-sampling",
        choices=("natural", "balanced"),
        default=default_skill_sampling,
        help=(
            "For --skill all, either retain the dataset's natural skill frequencies or "
            "oversample rare skills using --skill-weights."
        ),
    )
    parser.add_argument(
        "--skill-weights",
        default=None,
        help="Comma-separated weights for all annotated skills; balanced defaults to equal shares.",
    )
    parser.add_argument(
        "--prompt-source",
        choices=("task", "local"),
        default="local",
        help=(
            "Use the current segment's atomic skill instruction by default. "
            "Choose 'task' only for a full LIBERO task-prompt control experiment."
        ),
    )
    parser.add_argument("--episodes", type=int, nargs="*")
    parser.add_argument("--exp-name")
    parser.add_argument("--checkpoint-base-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--batch-size", type=int, default=4, help="Global batch size.")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--fsdp-devices", type=int, default=4)
    parser.add_argument("--steps", type=int, default=30_000)
    parser.add_argument("--warmup-steps", type=int, default=10_000)
    parser.add_argument("--peak-lr", type=float, default=5e-5)
    parser.add_argument("--final-lr", type=float, default=5e-5)
    parser.add_argument("--decay-steps", type=int, default=1_000_000)
    parser.add_argument(
        "--ema",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Maintain an exponential moving average of model parameters.",
    )
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--save-interval", type=int, default=1_000)
    parser.add_argument("--keep-period", type=int, default=5_000)
    parser.add_argument("--log-interval", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--wandb", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def _params_location(checkpoint: Path) -> Path:
    checkpoint = checkpoint.expanduser().resolve()
    params = checkpoint if checkpoint.name == "params" else checkpoint / "params"
    if not params.is_dir():
        raise FileNotFoundError(f"Checkpoint params directory not found: {params}")
    return params


def _validate_dataset(dataset_root: Path) -> None:
    info_path = dataset_root / "meta" / "info.json"
    if not info_path.is_file():
        raise FileNotFoundError(f"Not a LeRobot dataset root: {dataset_root}")
    with info_path.open(encoding="utf-8") as file:
        info = json.load(file)
    if "action" not in info.get("features", {}):
        raise ValueError("This training path requires the LeRobot v2.1 'action' field")


def make_config(args: argparse.Namespace) -> _config.TrainConfig:
    if args.overwrite and args.resume:
        raise ValueError("--overwrite and --resume cannot be used together")
    positive = {
        "batch-size": args.batch_size,
        "num-workers": args.num_workers,
        "fsdp-devices": args.fsdp_devices,
        "steps": args.steps,
        "warmup-steps": args.warmup_steps,
        "decay-steps": args.decay_steps,
        "save-interval": args.save_interval,
        "keep-period": args.keep_period,
        "log-interval": args.log_interval,
    }
    invalid = [name for name, value in positive.items() if value < 1]
    if invalid:
        raise ValueError(f"Expected positive values for: {', '.join(invalid)}")
    if args.batch_size % args.fsdp_devices != 0:
        raise ValueError("Global --batch-size must be divisible by --fsdp-devices")
    if args.ema and not 0.0 < args.ema_decay < 1.0:
        raise ValueError("--ema-decay must lie strictly between 0 and 1")
    if args.skill != "all" and args.skill_sampling != "natural":
        raise ValueError("--skill-sampling balanced is only valid with --skill all")
    if args.skill_weights is not None and (args.skill != "all" or args.skill_sampling != "balanced"):
        raise ValueError("--skill-weights requires --skill all --skill-sampling balanced")
    if not 0.0 <= args.augment_fraction < 1.0:
        raise ValueError("--augment-fraction must be in [0, 1)")
    augment_paths_supplied = args.augment_dataset_root is not None or args.augment_annotations is not None
    if args.augment_fraction == 0.0 and augment_paths_supplied:
        raise ValueError("set --augment-fraction above zero when augmentation paths are supplied")
    if args.augment_fraction > 0.0 and (args.augment_dataset_root is None or args.augment_annotations is None):
        raise ValueError(
            "--augment-dataset-root and --augment-annotations are required when --augment-fraction is positive"
        )

    dataset_root = args.dataset_root.expanduser().resolve()
    annotations = args.annotations.expanduser().resolve()
    norm_assets = args.norm_assets.expanduser().resolve()
    checkpoint_base_dir = args.checkpoint_base_dir.expanduser().resolve()
    _validate_dataset(dataset_root)
    if not annotations.is_file():
        raise FileNotFoundError(f"Annotation JSON not found: {annotations}")
    skills = annotation_skills(annotations, args.skills)
    if args.skill != "all":
        args.skill = skill_name(args.skill)
        if args.skill not in skills:
            raise ValueError(f"Skill {args.skill!r} has no annotation data; available={skills}")
    skill_sampling_weights = (
        sampling_weights(args.skill_weights, skills)
        if args.skill == "all" and args.skill_sampling == "balanced" else ()
    )
    additional_sources: tuple[_config.SkillDatasetSource, ...] = ()
    if args.augment_fraction > 0.0:
        assert args.augment_dataset_root is not None
        assert args.augment_annotations is not None
        augment_dataset_root = args.augment_dataset_root.expanduser().resolve()
        augment_annotations = args.augment_annotations.expanduser().resolve()
        _validate_dataset(augment_dataset_root)
        if not augment_annotations.is_file():
            raise FileNotFoundError(f"Augmentation annotation JSON not found: {augment_annotations}")
        additional_sources = (
            _config.SkillDatasetSource(
                repo_id=args.augment_repo_id,
                dataset_root=str(augment_dataset_root),
                annotation_json_path=str(augment_annotations),
                weight=args.augment_fraction,
            ),
        )
    normalize.resolve_directory(norm_assets, args.asset_id)

    config_name = "pi05_base_all_skills_full_ft" if args.skill == "all" else "pi05_libero_pick_full_ft"
    base = _config.get_config(config_name)
    assert isinstance(base.model, pi0_config.Pi0Config)
    assert isinstance(base.data, _config.LeRobotSkillDataConfig)
    assert isinstance(base.data.base_config, _config.SkillFilteredDataConfig)

    filtered_data = dataclasses.replace(
        base.data.base_config,
        annotation_json_path=str(annotations),
        skill=args.skill,
        require_action_chunk_in_skill=True,
        prompt_source=args.prompt_source,
        require_local_prompt_skill_match=True,
        skill_sampling_weights=skill_sampling_weights,
        primary_weight=1.0 - args.augment_fraction,
        additional_sources=additional_sources,
    )
    data = dataclasses.replace(
        base.data,
        repo_id=args.repo_id,
        dataset_root=str(dataset_root),
        episodes=None if args.episodes is None else tuple(args.episodes),
        assets=_config.AssetsConfig(assets_dir=str(norm_assets), asset_id=args.asset_id),
        base_config=filtered_data,
    )
    return dataclasses.replace(
        base,
        exp_name=(
            args.exp_name
            or f"{'all_skills' if args.skill == 'all' else args.skill}_full_ft_bs{args.batch_size}_v1"
        ),
        data=data,
        weight_loader=weight_loaders.CheckpointWeightLoader(str(_params_location(args.base_checkpoint))),
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=args.warmup_steps,
            peak_lr=args.peak_lr,
            decay_steps=args.decay_steps,
            decay_lr=args.final_lr,
        ),
        ema_decay=args.ema_decay if args.ema else None,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        fsdp_devices=args.fsdp_devices,
        num_train_steps=args.steps,
        log_interval=args.log_interval,
        save_interval=args.save_interval,
        keep_period=args.keep_period,
        checkpoint_base_dir=str(checkpoint_base_dir),
        seed=args.seed,
        overwrite=args.overwrite,
        resume=args.resume,
        wandb_enabled=args.wandb,
    )


def dry_run(config: _config.TrainConfig) -> None:
    loader = _data_loader.create_data_loader(config, shuffle=False, num_batches=1)
    batch = next(iter(loader))
    print(training_utils.array_tree_to_info(batch))
    print(f"Checkpoint output directory: {config.checkpoint_dir}")
    print("Dry run validates the filtered data path; it does not load the full base checkpoint.")


def main(*, default_skill: str = "all", default_skill_sampling: str = "balanced") -> None:
    args = parse_args(
        default_skill=default_skill,
        default_skill_sampling=default_skill_sampling,
    )
    config = make_config(args)
    initial_lr = args.peak_lr / (args.warmup_steps + 1)
    print("Training mode: dense full fine-tuning (all model parameters trainable)")
    print(f"Initialization params: {config.weight_loader.params_path}")
    print(f"Skill filter: {args.skill}")
    print(f"Prompt source: {args.prompt_source}")
    if args.skill == "all":
        print(f"Skill sampling: {args.skill_sampling}")
        if args.skill_sampling == "balanced":
            print(f"Requested skill weights: {dict(config.data.base_config.skill_sampling_weights)}")
    if args.augment_fraction > 0.0:
        print(
            "Dataset action-chunk mixture: "
            f"primary={1.0 - args.augment_fraction:.1%}, "
            f"augmentation={args.augment_fraction:.1%}"
        )
        print(f"Augmentation root: {args.augment_dataset_root.expanduser().resolve()}")
    else:
        print("Dataset action-chunk mixture: primary=100.0%")
    print(f"Global batch / FSDP devices: {config.batch_size} / {config.fsdp_devices}")
    print(f"EMA: {'enabled' if config.ema_decay is not None else 'disabled'}")
    print(f"LR warmup: approximately {initial_lr:.6g} -> {args.peak_lr:.6g} over {args.warmup_steps} optimizer steps")
    if args.dry_run:
        dry_run(config)
        return
    _trainer.main(config)


if __name__ == "__main__":
    main()
