"""Shared manifest/config validation for building and serving named LoRA banks."""

import dataclasses
from pathlib import Path

from openpi.training.skill_taxonomy import skill_name


def validate_manifest(manifest: dict) -> dict[str, int]:
    if (
        not isinstance(manifest, dict) or type(manifest.get("schema_version")) is not int
        or manifest["schema_version"] not in (1, 2)
    ):
        raise ValueError("Unsupported LoRA bank manifest schema_version")
    raw = manifest.get("skill_to_adapter")
    if not isinstance(raw, dict) or not raw:
        raise ValueError("LoRA bank manifest requires a nonempty skill_to_adapter")
    mapping = {}
    for key, value in raw.items():
        if not isinstance(key, str):
            raise ValueError("Skill names must be strings")
        name = skill_name(key)
        if name in mapping or name != key:
            raise ValueError("Manifest skill names must be unique canonical lowercase labels")
        if type(value) is not int:
            raise ValueError("Adapter IDs must be integers")
        mapping[name] = value
    if sorted(mapping.values()) != list(range(len(mapping))):
        raise ValueError("Adapter IDs must be unique contiguous integers starting at zero")
    size = manifest.get("bank_size")
    if type(size) is not int or size != len(mapping):
        raise ValueError("Manifest bank_size does not match skill_to_adapter")
    if type(manifest.get("adapter_axis", 1)) is not int or manifest.get("adapter_axis", 1) != 1:
        raise ValueError("Only scanned LoRA bank adapter_axis=1 is supported")
    if not isinstance(manifest.get("config_name"), str) or not manifest["config_name"]:
        raise ValueError("Manifest requires config_name")
    if manifest.get("schema_version") == 2 and not manifest.get("asset_id"):
        raise ValueError("Manifest schema 2 requires asset_id")
    return mapping


def configure_bank_model(train_config, manifest: dict):
    """Return a fresh config; the manifest determines the adapter count."""
    mapping = validate_manifest(manifest)
    if manifest["config_name"] != train_config.name:
        raise ValueError(
            f"Manifest requires config {manifest['config_name']!r}, but {train_config.name!r} was selected"
        )
    if getattr(train_config.model, "lora_bank_size", None) is None:
        raise ValueError("Selected model config is not bank-enabled")
    return dataclasses.replace(
        train_config,
        model=dataclasses.replace(train_config.model, lora_bank_size=len(mapping)),
    )


def resolve_asset_id(checkpoint: Path, asset_id: str | None = None) -> str:
    """Never guess among multiple normalization assets or fall back to another dataset."""
    assets = checkpoint / "assets"
    if asset_id is None:
        candidates = sorted(path.parent.name for path in assets.glob("*/norm_stats.json") if path.is_file())
        if len(candidates) != 1:
            raise ValueError(
                f"Expected one normalization asset under {assets}, found {candidates}; specify --asset-id"
            )
        asset_id = candidates[0]
    if (
        not isinstance(asset_id, str) or not asset_id or asset_id in {".", ".."}
        or Path(asset_id).name != asset_id or "\\" in asset_id
    ):
        raise ValueError(f"Invalid local normalization asset_id: {asset_id!r}")
    path = assets / asset_id / "norm_stats.json"
    if not path.is_file():
        raise FileNotFoundError(f"Norm stats not found: {path}")
    return asset_id
