"""Standalone RoboDojo JAX entries: shared statistics, full FT, and skill LoRA.

Run from training/vla with PYTHONPATH=src. This entry never starts an evaluation
server or robot executor and never alters the LIBERO training configurations.
"""

import argparse
import dataclasses
import json
from pathlib import Path

import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("full", "lora"), default="full")
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--repo-id", default="RoboDojo-Benchmark/RoboDojo")
    parser.add_argument("--episodes", type=int, nargs="+")
    parser.add_argument("--allow-pending-validation", action="store_true")
    parser.add_argument("--skill", default="all")
    parser.add_argument("--base-checkpoint", type=Path)
    parser.add_argument("--norm-assets", type=Path, default=Path("assets"))
    parser.add_argument("--asset-id", default="robodojo")
    parser.add_argument("--compute-norm-stats", action="store_true")
    parser.add_argument(
        "--max-stats-frames", type=int, help="Sample size for smoke-test statistics, not full-data stats"
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--exp-name", default="robodojo_smoke")
    parser.add_argument("--checkpoint-base-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--fsdp-devices", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--action-horizon", type=int, default=10)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--peak-lr", type=float, default=None)
    parser.add_argument("--final-lr", type=float, default=None)
    parser.add_argument("--ema", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--save-interval", type=int, default=500)
    parser.add_argument("--keep-period", type=int, default=None)
    parser.add_argument("--log-interval", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--wandb", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def make_config(args):
    from openpi.shared import normalize
    from openpi.training import config
    from openpi.training import optimizer
    from openpi.training import weight_loaders
    from openpi.training.robodojo_config import LeRobotRoboDojoDataConfig
    from openpi.training.robodojo_config import RoboDojoDataConfig

    for name in (
        "batch_size",
        "fsdp_devices",
        "action_horizon",
        "steps",
        "warmup_steps",
        "save_interval",
        "log_interval",
    ):
        if getattr(args, name) < 1:
            raise ValueError(f"{name} must be positive")
    if args.num_workers < 0 or args.batch_size % args.fsdp_devices:
        raise ValueError("num_workers must be nonnegative; batch size must be divisible by fsdp_devices")
    if args.steps <= args.warmup_steps:
        raise ValueError("steps must exceed warmup_steps")
    if args.keep_period is not None and args.keep_period < 1:
        raise ValueError("keep_period must be positive")
    if args.max_stats_frames is not None and args.max_stats_frames < 2:
        raise ValueError("max_stats_frames must be at least 2")
    if not 0 < args.ema_decay < 1:
        raise ValueError("ema_decay must lie between 0 and 1")
    if args.stage == "lora" and args.skill == "all" and not args.compute_norm_stats:
        raise ValueError("Stage lora requires an explicit --skill")
    if args.compute_norm_stats and (args.skill != "all" or args.dry_run):
        raise ValueError("Compute shared stats with --skill all, separately from --dry-run")
    base = config.get_config("pi05_base_all_skills_full_ft" if args.stage == "full" else "pi05_base_skill_lora")
    if not args.compute_norm_stats:
        directory = normalize.resolve_directory(args.norm_assets.resolve(), args.asset_id)
        stats = normalize.load(directory)
        for key in ("state", "actions"):
            if key not in stats or np.asarray(stats[key].mean).shape != (14,):
                raise ValueError("RoboDojo requires its own 14-dimensional state/action statistics")
    params = None
    if args.base_checkpoint is not None:
        params = args.base_checkpoint.expanduser().resolve()
        if params.name != "params":
            params /= "params"
        if not params.is_dir():
            raise FileNotFoundError(params)
    if not args.dry_run and not args.compute_norm_stats and params is None:
        raise ValueError("Training requires --base-checkpoint (stage 1: pi05_base; stage 2: RoboDojo dense checkpoint)")
    peak = args.peak_lr if args.peak_lr is not None else (3e-5 if args.stage == "full" else 2e-5)
    final = args.final_lr if args.final_lr is not None else peak / 10
    if not np.isfinite(peak) or not np.isfinite(final) or not 0 < final <= peak:
        raise ValueError("Expected finite 0 < final_lr <= peak_lr")
    data = LeRobotRoboDojoDataConfig(
        repo_id=args.repo_id,
        dataset_root=str(args.dataset_root.expanduser().resolve()),
        episodes=None if args.episodes is None else tuple(args.episodes),
        assets=config.AssetsConfig(assets_dir=str(args.norm_assets.resolve()), asset_id=args.asset_id),
        base_config=RoboDojoDataConfig(
            action_sequence_keys=("action",),
            annotation_json_path=str(args.annotations.resolve()),
            skill=args.skill,
            allow_pending_validation=args.allow_pending_validation,
        ),
    )
    return dataclasses.replace(
        base,
        name=f"pi05_robodojo_{args.stage}",
        exp_name=args.exp_name,
        model=dataclasses.replace(base.model, action_horizon=args.action_horizon),
        data=data,
        weight_loader=weight_loaders.CheckpointWeightLoader(str(params)) if params else base.weight_loader,
        lr_schedule=optimizer.CosineDecaySchedule(
            warmup_steps=args.warmup_steps,
            peak_lr=peak,
            decay_steps=args.steps,
            decay_lr=final,
        ),
        ema_decay=args.ema_decay if args.ema else None,
        batch_size=args.batch_size,
        fsdp_devices=args.fsdp_devices,
        num_workers=args.num_workers,
        num_train_steps=args.steps,
        save_interval=args.save_interval,
        keep_period=args.keep_period,
        log_interval=args.log_interval,
        seed=args.seed,
        wandb_enabled=args.wandb,
        checkpoint_base_dir=str(args.checkpoint_base_dir.resolve()),
        resume=args.resume,
        overwrite=False,
        policy_metadata={
            "dataset_type": "robodojo",
            "action_space": "absolute_joint_position",
            "action_dim": 14,
            "actor_required": True,
            "actor_prompt_version": 1,
            "execution_guard_required": True,
        },
    )


def compute_stats(config, args):
    from openpi.shared import normalize
    from openpi.training import data_loader

    destination = args.norm_assets.resolve() / args.asset_id
    if (destination / "norm_stats.json").exists() or (destination / "robodojo_stats_provenance.json").exists():
        raise FileExistsError(f"Refusing to overwrite shared statistics at {destination}")
    data = config.data.create(config.assets_dirs, config.model)
    dataset = data_loader.create_torch_dataset(data, config.model.action_horizon, config.model)
    indices = np.arange(len(dataset))
    if args.max_stats_frames is not None and args.max_stats_frames < len(indices):
        indices = np.random.default_rng(args.seed).choice(indices, size=args.max_stats_frames, replace=False)
    state_stats = normalize.RunningStats()
    action_stats = [normalize.RunningStats() for _ in range(14)]
    counts = np.zeros(14, dtype=int)
    for offset in range(0, len(indices), 256):
        samples = [dataset.numeric_sample(int(i)) for i in indices[offset : offset + 256]]
        state_stats.update(np.stack([sample[0] for sample in samples]))
        for channel in range(14):
            values = [action[:, channel] for _, action, mask in samples if mask[channel]]
            if values:
                array = np.concatenate(values)[:, None]
                action_stats[channel].update(array)
                counts[channel] += len(array)
        if offset % 2560 == 0:
            print(f"Statistics: {min(offset + 256, len(indices))}/{len(indices)} frames", flush=True)
    if np.any(counts < 2):
        raise ValueError(f"Insufficient supervised action coverage per channel: {counts.tolist()}")
    per_channel = [stats.get_statistics() for stats in action_stats]
    actions = normalize.NormStats(
        **{key: np.concatenate([getattr(stats, key) for stats in per_channel]) for key in ("mean", "std", "q01", "q99")}
    )
    normalize.save(destination, {"state": state_stats.get_statistics(), "actions": actions})
    provenance = {
        "dataset_root": str(args.dataset_root.resolve()),
        "annotations": str(args.annotations.resolve()),
        "episodes": args.episodes,
        "sampled_frames": len(indices),
        "available_frames": len(dataset),
        "action_counts": counts.tolist(),
        "skill_actor_frames": dataset.coverage,
        "action_horizon": args.action_horizon,
        "fps": dataset.fps,
        "action_stats": "actor-supervised channels, including repeated segment-end targets",
        "smoke_only": args.episodes is not None or args.max_stats_frames is not None,
    }
    (destination / "robodojo_stats_provenance.json").write_text(json.dumps(provenance, indent=2))
    print(f"Shared statistics saved to {destination}; subset statistics are for smoke tests only")


def main():
    args = parse_args()
    config = make_config(args)
    if args.compute_norm_stats:
        compute_stats(config, args)
        return
    if args.dry_run:
        from openpi.training import data_loader
        from openpi.training import utils

        batch = next(iter(data_loader.create_data_loader(config, shuffle=False, num_batches=1)))
        observation, actions = batch
        mask = np.asarray(observation.action_loss_mask)
        if mask.shape != actions.shape or np.any(mask[..., 14:]) or not np.all(np.isin(mask.sum(-1), (7, 14))):
            raise ValueError("Invalid actor loss mask after full transform pipeline")
        print(utils.array_tree_to_info(batch))
        print(f"Actor channels per target: {np.unique(mask.sum(-1))}")
        print(f"Checkpoint destination: {config.checkpoint_dir}")
        print("Dry run passed; no model weights loaded, no optimization or robot execution performed.")
        return
    import trainer

    trainer.main(config)


if __name__ == "__main__":
    main()
