"""Merge independently trained skill LoRAs into one dynamically selectable bank.

The dense weights must be identical across all expert checkpoints. Only leaves
whose path contains ``lora`` are stacked. Since Gemma layers are already
scanned on axis 0, the adapter bank is inserted on axis 1. The base checkpoint
supplies normalization assets and provenance; the first expert supplies the
shared frozen dense tensors to avoid restoring a much larger full-FT checkpoint.
"""

from __future__ import annotations

import argparse
import gc
import json
import pathlib
import shutil
import sys
import tempfile
from typing import Any

import flax.nnx as nnx
import flax.traverse_util
import jax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp

# Use this checkout even when the interpreter belongs to another environment.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from openpi.shared import lora_bank
from openpi.training import config as _config
from openpi.training.skill_taxonomy import skill_name, validate_skills


def _parse_experts(values: list[str]) -> dict[str, pathlib.Path]:
    experts: dict[str, pathlib.Path] = {}
    for value in values:
        try:
            skill, raw_path = value.split("=", maxsplit=1)
        except ValueError as exc:
            raise ValueError(f"Invalid --expert {value!r}; expected SKILL=CHECKPOINT") from exc
        skill = skill_name(skill)
        if skill in experts:
            raise ValueError(f"Duplicate expert for skill {skill!r}")
        if not raw_path.strip():
            raise ValueError(f"Empty checkpoint path for skill {skill!r}")
        experts[skill] = pathlib.Path(raw_path).expanduser().resolve()

    validate_skills(experts)
    return experts


def _flatten(params: Any) -> dict[tuple[str, ...], np.ndarray]:
    return flax.traverse_util.flatten_dict(params)


def _is_lora_path(path: tuple[str, ...]) -> bool:
    return any("lora" in str(part).lower() for part in path)


def _format_path(path: tuple[str, ...]) -> str:
    return "/".join(path)


def _assert_same_array(actual: np.ndarray, expected: np.ndarray, *, label: str) -> None:
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        raise ValueError(
            f"{label} shape/dtype mismatch: {actual.shape} {actual.dtype} != {expected.shape} {expected.dtype}"
        )
    if not np.array_equal(actual, expected):
        raise ValueError(f"{label} values differ")


def _restore(
    checkpoint: pathlib.Path,
    target_state: nnx.State,
    *,
    lora_only: bool = False,
) -> dict[tuple[str, ...], np.ndarray]:
    params_dir = checkpoint / "params"
    if not params_dir.is_dir():
        raise FileNotFoundError(f"Checkpoint params not found: {params_dir}")
    restore_target = target_state
    if lora_only:
        restore_target = jax.tree.map_with_path(
            lambda path, value: value if "lora" in "/".join(str(key).lower() for key in path) else ocp.PLACEHOLDER,
            target_state,
        )
    item = {"params": restore_target}
    restore_args = jax.tree.map(
        lambda value: (
            ocp.RestoreArgs(restore_type=type(ocp.PLACEHOLDER))
            if value is ocp.PLACEHOLDER
            else ocp.ArrayRestoreArgs(restore_type=np.ndarray, dtype=jnp.bfloat16)
        ),
        item,
    )
    with ocp.PyTreeCheckpointer() as checkpointer:
        restored = checkpointer.restore(
            params_dir,
            args=ocp.args.PyTreeRestore(item=item, restore_args=restore_args),
        )["params"]
    params = restored.to_pure_dict() if hasattr(restored, "to_pure_dict") else restored
    return _flatten(params)


def _make_target_state(source_config_name: str) -> nnx.State:
    source_config = _config.get_config(source_config_name)
    if getattr(source_config.model, "lora_bank_size", None) is not None:
        raise ValueError("The source config must use the legacy single-adapter LoRA layout")
    abstract_model = nnx.eval_shape(source_config.model.create, jax.random.key(0))
    return nnx.state(abstract_model, nnx.Param)


def _restore_pure_params(
    checkpoint: pathlib.Path,
    target_params: dict[str, Any],
) -> dict[tuple[str, ...], np.ndarray]:
    """Restore a builder-produced pure-dict checkpoint without metadata discovery."""
    item = {"params": target_params}
    restore_args = jax.tree.map(
        lambda _: ocp.ArrayRestoreArgs(restore_type=np.ndarray, dtype=jnp.bfloat16),
        item,
    )
    with ocp.PyTreeCheckpointer() as checkpointer:
        params = checkpointer.restore(
            checkpoint / "params",
            args=ocp.args.PyTreeRestore(item=item, restore_args=restore_args),
        )["params"]
    return _flatten(params)


def _norm_stats_path(checkpoint: pathlib.Path, asset_id: str) -> pathlib.Path:
    path = checkpoint / "assets" / asset_id / "norm_stats.json"
    if not path.is_file():
        raise FileNotFoundError(f"Norm stats not found: {path}")
    return path


def _bank_target(config) -> dict:
    model = nnx.eval_shape(config.model.create, jax.random.key(0))
    return nnx.state(model, nnx.Param).to_pure_dict()


def _check_bank_shapes(bank_flat, bank_target) -> None:
    expected = _flatten(bank_target)
    if set(bank_flat) != set(expected):
        raise ValueError("Bank parameter tree differs from the selected bank model config")
    for path, value in bank_flat.items():
        if value.shape != expected[path].shape:
            raise ValueError(
                f"Bank shape mismatch at {_format_path(path)}: {value.shape} != {expected[path].shape}"
            )


def build_bank(
    *,
    base_checkpoint: pathlib.Path,
    experts: dict[str, pathlib.Path],
    output: pathlib.Path,
    config_name: str,
    source_config_name: str,
    verify_dense: bool,
    asset_id: str | None = None,
    include_source_paths: bool = False,
) -> None:
    base_checkpoint = base_checkpoint.expanduser().resolve()
    output = output.expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)

    skill_order = validate_skills(experts)
    if tuple(experts) != skill_order:
        raise ValueError("Expert dictionary keys must be canonical skill names")
    asset_id = lora_bank.resolve_asset_id(base_checkpoint, asset_id)
    base_stats = _norm_stats_path(base_checkpoint, asset_id).read_bytes()
    manifest = {
        "schema_version": 2,
        "config_name": config_name,
        "source_config_name": source_config_name,
        "bank_size": len(skill_order),
        "skill_to_adapter": {skill: index for index, skill in enumerate(skill_order)},
        "asset_id": asset_id,
        "adapter_axis": 1,
        "dense_validation": "all_experts_exact" if verify_dense else "not_verified",
    }
    if include_source_paths:
        manifest.update(
            {
                "base_checkpoint": str(base_checkpoint),
                "dense_source": str(experts[skill_order[0]]),
                "expert_checkpoints": {skill: str(experts[skill]) for skill in skill_order},
            }
        )
    bank_config = lora_bank.configure_bank_model(_config.get_config(config_name), manifest)
    target_state = _make_target_state(source_config_name)
    lora_by_path: dict[tuple[str, ...], list[np.ndarray]] = {}
    expected_lora_paths: set[tuple[str, ...]] | None = None
    dense_reference: dict[tuple[str, ...], np.ndarray] | None = None

    for skill in skill_order:
        checkpoint = experts[skill]
        if _norm_stats_path(checkpoint, asset_id).read_bytes() != base_stats:
            raise ValueError(f"Norm stats for {skill!r} differ from the base checkpoint")

        print(f"Restoring {skill}: {checkpoint}", flush=True)
        lora_only = dense_reference is not None and not verify_dense
        expert_flat = _restore(checkpoint, target_state, lora_only=lora_only)
        dense_paths = {path for path in expert_flat if not _is_lora_path(path)}
        if dense_reference is None:
            dense_reference = {path: expert_flat[path] for path in dense_paths}
        elif verify_dense:
            if dense_paths != set(dense_reference):
                missing = sorted(_format_path(path) for path in set(dense_reference) - dense_paths)
                extra = sorted(_format_path(path) for path in dense_paths - set(dense_reference))
                raise ValueError(f"Dense parameter paths differ for {skill}: missing={missing[:5]}, extra={extra[:5]}")
            for path in dense_paths:
                _assert_same_array(
                    expert_flat[path],
                    dense_reference[path],
                    label=f"{skill}:{_format_path(path)}",
                )

        lora_paths = {path for path in expert_flat if _is_lora_path(path)}
        if not lora_paths:
            raise ValueError(f"No LoRA parameters found in {checkpoint}")
        if expected_lora_paths is None:
            expected_lora_paths = lora_paths
        elif lora_paths != expected_lora_paths:
            raise ValueError(f"LoRA parameter paths differ for skill {skill!r}")

        for path in sorted(lora_paths):
            lora_by_path.setdefault(path, []).append(np.asarray(expert_flat[path]))
        del expert_flat
        gc.collect()
        print(f"Validated {skill}: {checkpoint}", flush=True)

    assert expected_lora_paths is not None
    assert dense_reference is not None
    bank_flat = dict(dense_reference)
    for path, adapters in lora_by_path.items():
        reference = adapters[0]
        for skill, adapter in zip(skill_order[1:], adapters[1:], strict=True):
            if adapter.shape != reference.shape or adapter.dtype != reference.dtype:
                raise ValueError(f"LoRA shape/dtype mismatch at {skill}:{_format_path(path)}")
        if reference.ndim == 0:
            raise ValueError(f"Cannot insert bank axis into scalar LoRA parameter {_format_path(path)}")
        bank_flat[path] = np.stack(adapters, axis=1)

    bank_params = flax.traverse_util.unflatten_dict(bank_flat)
    _check_bank_shapes(bank_flat, _bank_target(bank_config))
    manifest["lora_leaf_count"] = len(lora_by_path)

    temp_dir = pathlib.Path(tempfile.mkdtemp(prefix=f".{output.name}.tmp-", dir=output.parent))
    try:
        with ocp.PyTreeCheckpointer() as checkpointer:
            checkpointer.save(
                temp_dir / "params",
                args=ocp.args.PyTreeSave({"params": bank_params}),
            )
        shutil.copytree(base_checkpoint / "assets", temp_dir / "assets")
        (temp_dir / "expert_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        temp_dir.rename(output)
    except Exception:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise

    print(f"Saved LoRA bank to {output}")
    print(json.dumps(manifest["skill_to_adapter"], indent=2))


def verify_bank(
    *,
    experts: dict[str, pathlib.Path],
    output: pathlib.Path,
    config_name: str,
    source_config_name: str,
    verify_dense: bool,
) -> None:
    output = output.expanduser().resolve()
    manifest_path = output / "expert_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Bank manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text())
    mapping = lora_bank.validate_manifest(manifest)
    if set(experts) != set(mapping):
        raise ValueError("Saved manifest skills do not match the requested experts")
    if manifest.get("source_config_name") != source_config_name:
        raise ValueError("Saved manifest source_config_name does not match the requested config")
    asset_id = lora_bank.resolve_asset_id(output, manifest.get("asset_id"))
    bank_stats = _norm_stats_path(output, asset_id).read_bytes()
    for skill, checkpoint in experts.items():
        if _norm_stats_path(checkpoint, asset_id).read_bytes() != bank_stats:
            raise ValueError(f"Norm stats for {skill!r} differ from the saved bank")

    bank_config = lora_bank.configure_bank_model(_config.get_config(config_name), manifest)
    bank_target = _bank_target(bank_config)
    print(f"Restoring saved bank: {output}", flush=True)
    bank_flat = _restore_pure_params(output, bank_target)
    _check_bank_shapes(bank_flat, bank_target)
    # Exercise the same model/config shape checks used by policy startup.
    bank_config.model.load(flax.traverse_util.unflatten_dict(bank_flat))
    print(f"Loaded bank with model config {config_name}", flush=True)

    source_target = _make_target_state(source_config_name)
    bank_lora_paths = {path for path in bank_flat if _is_lora_path(path)}
    bank_dense_paths = set(bank_flat) - bank_lora_paths
    for skill, adapter_id in sorted(mapping.items(), key=lambda item: item[1]):
        print(f"Comparing adapter {adapter_id} ({skill})", flush=True)
        expert_flat = _restore(experts[skill], source_target, lora_only=not verify_dense)
        expert_lora_paths = {path for path in expert_flat if _is_lora_path(path)}
        if expert_lora_paths != bank_lora_paths:
            raise ValueError(f"LoRA parameter paths differ for skill {skill!r}")
        for path in bank_lora_paths:
            _assert_same_array(
                bank_flat[path][:, adapter_id, ...],
                expert_flat[path],
                label=f"saved-bank:{skill}:{_format_path(path)}",
            )
        if verify_dense:
            expert_dense_paths = set(expert_flat) - expert_lora_paths
            if expert_dense_paths != bank_dense_paths:
                raise ValueError(f"Dense parameter paths differ for skill {skill!r}")
            for path in bank_dense_paths:
                _assert_same_array(
                    bank_flat[path],
                    expert_flat[path],
                    label=f"saved-bank-dense:{skill}:{_format_path(path)}",
                )
        print(f"Verified adapter {adapter_id} ({skill})", flush=True)
        del expert_flat
        gc.collect()

    if verify_dense:
        manifest["dense_validation"] = "all_experts_exact_postbuild"
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    print(f"Verified saved LoRA bank: {output}")


def verify_policy_load(*, output: pathlib.Path, config_name: str) -> None:
    """Load the production Policy in a fresh process-sized memory footprint."""
    from openpi.policies import policy_config

    output = output.expanduser().resolve()
    manifest = json.loads((output / "expert_manifest.json").read_text())
    expected_mapping = lora_bank.validate_manifest(manifest)
    bank_config = _config.get_config(config_name)
    policy = policy_config.create_trained_policy(bank_config, output)
    if policy.skill_to_adapter != expected_mapping:
        raise ValueError(f"Policy routing mismatch: {policy.skill_to_adapter} != {expected_mapping}")
    print(f"Loaded trained policy with routing {policy.skill_to_adapter}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-checkpoint", type=pathlib.Path)
    parser.add_argument("--asset-id", help="Normalization asset ID; infer only when the base has exactly one.")
    parser.add_argument(
        "--expert",
        action="append",
        default=[],
        help="Repeat once per expert as SKILL=CHECKPOINT; input order determines adapter IDs.",
    )
    parser.add_argument("--output", type=pathlib.Path, required=True)
    parser.add_argument("--config-name", default="pi05_base_skill_lora_bank")
    parser.add_argument("--source-config-name", default="pi05_base_skill_lora")
    parser.add_argument(
        "--verify-dense",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Compare all shared dense tensors (default: enabled; --no-verify-dense skips this check)",
    )
    parser.add_argument(
        "--include-source-paths",
        action="store_true",
        help="Record local checkpoint paths in the manifest. Disabled by default for portable releases.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify an existing output checkpoint against the supplied experts",
    )
    parser.add_argument(
        "--policy-load-only",
        action="store_true",
        help="Load an existing bank through the production Policy entry point",
    )
    args = parser.parse_args()
    if args.policy_load_only and args.verify_only:
        parser.error("--policy-load-only and --verify-only are mutually exclusive")
    if args.policy_load_only:
        verify_policy_load(output=args.output, config_name=args.config_name)
        return
    if not args.expert:
        parser.error("At least one --expert is required")
    experts = _parse_experts(args.expert)
    if args.verify_only:
        verify_bank(
            experts=experts,
            output=args.output,
            config_name=args.config_name,
            source_config_name=args.source_config_name,
            verify_dense=args.verify_dense,
        )
        return
    if args.base_checkpoint is None:
        parser.error("--base-checkpoint is required when building a bank")
    build_bank(
        base_checkpoint=args.base_checkpoint,
        experts=experts,
        output=args.output,
        config_name=args.config_name,
        source_config_name=args.source_config_name,
        verify_dense=args.verify_dense,
        asset_id=args.asset_id,
        include_source_paths=args.include_source_paths,
    )


if __name__ == "__main__":
    main()
