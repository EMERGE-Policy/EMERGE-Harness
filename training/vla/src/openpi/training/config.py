import abc
from collections.abc import Sequence
import dataclasses
import difflib
import logging
import pathlib
from typing import Any, Literal, Protocol, TypeAlias

import etils.epath as epath
import flax.nnx as nnx
from typing_extensions import override
import tyro

import openpi.models.model as _model
import openpi.models.pi0_config as pi0_config
import openpi.models.tokenizer as _tokenizer
import openpi.policies.libero_policy as libero_policy
import openpi.shared.download as _download
import openpi.shared.nnx_utils as nnx_utils
import openpi.shared.normalize as _normalize
import openpi.training.optimizer as _optimizer
import openpi.training.weight_loaders as weight_loaders
import openpi.transforms as _transforms

ModelType: TypeAlias = _model.ModelType
# Work around a tyro issue with using nnx.filterlib.Filter directly.
Filter: TypeAlias = nnx.filterlib.Filter


@dataclasses.dataclass(frozen=True)
class AssetsConfig:
    """Normalization assets copied into the resulting checkpoint."""

    assets_dir: str | None = None
    asset_id: str | None = None


@dataclasses.dataclass(frozen=True)
class DataConfig:
    """Dataset location and ordered preprocessing transforms."""

    repo_id: str | None = None
    dataset_root: str | None = None
    episodes: Sequence[int] | None = None
    asset_id: str | None = None
    norm_stats: dict[str, _transforms.NormStats] | None = None
    repack_transforms: _transforms.Group = dataclasses.field(default_factory=_transforms.Group)
    data_transforms: _transforms.Group = dataclasses.field(default_factory=_transforms.Group)
    model_transforms: _transforms.Group = dataclasses.field(default_factory=_transforms.Group)
    use_quantile_norm: bool = False
    action_sequence_keys: Sequence[str] = ("actions",)
    prompt_from_task: bool = False


@dataclasses.dataclass(frozen=True)
class SkillDatasetSource:
    """One additional skill-filtered LeRobot source in a weighted mixture."""

    repo_id: str
    dataset_root: str
    annotation_json_path: str
    weight: float
    episodes: Sequence[int] | None = None


@dataclasses.dataclass(frozen=True)
class SkillFilteredDataConfig(DataConfig):
    """Standard LeRobot data restricted to annotated skill segments."""

    annotation_json_path: str | None = None
    skill: str = "pick"
    # Repeat segment endpoint targets (and set *_is_pad) instead of reading targets from adjacent skills.
    # False permits action chunks to cross skill boundaries and is intended only for ablations.
    require_action_chunk_in_skill: bool = True
    prompt_source: Literal["local", "task"] = "local"
    require_local_prompt_skill_match: bool = True
    # Optional per-skill sampling weights. This is used with skill="all" to
    # keep rare atomic skills from being drowned out by pick/place rows.
    skill_sampling_weights: Sequence[tuple[str, float]] = ()
    primary_weight: float = 1.0
    additional_sources: Sequence[SkillDatasetSource] = ()


class GroupFactory(Protocol):
    def __call__(self, model_config: _model.BaseModelConfig) -> _transforms.Group:
        ...


@dataclasses.dataclass(frozen=True)
class ModelTransformFactory(GroupFactory):
    """Build model-specific tokenization and input transforms."""

    default_prompt: str | None = None

    def __call__(self, model_config: _model.BaseModelConfig) -> _transforms.Group:
        match model_config.model_type:
            case _model.ModelType.PI0 | _model.ModelType.PI05:
                if isinstance(model_config, pi0_config.Pi0AtomicConfig):
                    return _transforms.Group(
                        inputs=[
                            _transforms.InjectDefaultPrompt(self.default_prompt),
                            _transforms.ResizeImages(224, 224),
                            _transforms.AtomicTokenizePrompt(
                                _tokenizer.AtomicPaligemmaTokenizer(model_config.max_token_len),
                            ),
                            _transforms.PadStatesAndActions(model_config.action_dim),
                        ],
                        outputs=[
                            _transforms.ExtractThoughts(
                                _tokenizer.AtomicPaligemmaTokenizer(model_config.max_token_len),
                            ),
                        ],
                    )
                assert isinstance(model_config, pi0_config.Pi0Config)
                return _transforms.Group(
                    inputs=[
                        _transforms.InjectDefaultPrompt(self.default_prompt),
                        _transforms.ResizeImages(224, 224),
                        _transforms.TokenizePrompt(
                            _tokenizer.PaligemmaTokenizer(model_config.max_token_len),
                            discrete_state_input=model_config.discrete_state_input,
                        ),
                        _transforms.PadStatesAndActions(model_config.action_dim),
                    ]
                )
            case _model.ModelType.PI0_ATOMIC:
                return _transforms.Group(
                    inputs=[
                        _transforms.InjectDefaultPrompt(self.default_prompt),
                        _transforms.ResizeImages(224, 224),
                        _transforms.AtomicTokenizePrompt(
                            _tokenizer.AtomicPaligemmaTokenizer(model_config.max_token_len),
                        ),
                        _transforms.PadStatesAndActions(model_config.action_dim),
                    ],
                    outputs=[
                        _transforms.ExtractThoughts(
                            _tokenizer.AtomicPaligemmaTokenizer(model_config.max_token_len),
                        ),
                    ],
                )
            case _model.ModelType.PI0_FAST:
                tokenizer_cls = (
                    _tokenizer.FASTTokenizer
                    if model_config.fast_model_tokenizer is None
                    else model_config.fast_model_tokenizer
                )
                tokenizer_kwargs = (
                    {} if model_config.fast_model_tokenizer_kwargs is None else model_config.fast_model_tokenizer_kwargs
                )
                return _transforms.Group(
                    inputs=[
                        _transforms.InjectDefaultPrompt(self.default_prompt),
                        _transforms.ResizeImages(224, 224),
                        _transforms.TokenizeFASTInputs(
                            tokenizer_cls(model_config.max_token_len, **tokenizer_kwargs),
                        ),
                    ],
                    outputs=[
                        _transforms.ExtractFASTActions(
                            tokenizer_cls(model_config.max_token_len, **tokenizer_kwargs),
                            action_horizon=model_config.action_horizon,
                            action_dim=model_config.action_dim,
                        )
                    ],
                )


@dataclasses.dataclass(frozen=True)
class DataConfigFactory(abc.ABC):
    """Create a runtime data configuration from dataset and asset locations."""

    repo_id: str = tyro.MISSING
    dataset_root: str | None = None
    episodes: Sequence[int] | None = None
    assets: AssetsConfig = dataclasses.field(default_factory=AssetsConfig)
    base_config: tyro.conf.Suppress[DataConfig | None] = None

    @abc.abstractmethod
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        ...

    def create_base_config(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        repo_id = self.repo_id if self.repo_id is not tyro.MISSING else None
        asset_id = self.assets.asset_id or repo_id
        return dataclasses.replace(
            self.base_config or DataConfig(),
            repo_id=repo_id,
            dataset_root=self.dataset_root,
            episodes=self.episodes,
            asset_id=asset_id,
            norm_stats=self._load_norm_stats(epath.Path(self.assets.assets_dir or assets_dirs), asset_id),
            use_quantile_norm=model_config.model_type != ModelType.PI0,
        )

    def _load_norm_stats(self, assets_dir: epath.Path, asset_id: str | None) -> dict[str, _transforms.NormStats] | None:
        if asset_id is None:
            return None
        data_assets_dir = str(assets_dir / asset_id)
        try:
            if "://" not in str(assets_dir):
                data_assets_dir = str(_normalize.resolve_directory(str(assets_dir), asset_id))
            norm_stats = _normalize.load(_download.maybe_download(data_assets_dir))
            logging.info(f"Loaded norm stats from {data_assets_dir}")
            return norm_stats
        except FileNotFoundError:
            logging.info(f"Norm stats not found in {data_assets_dir}, skipping.")
        return None


@dataclasses.dataclass(frozen=True)
class LeRobotSkillDataConfig(DataConfigFactory):
    """Standard pi0.5 LIBERO transforms with JSON used only for row filtering."""

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        repack_transform = _transforms.Group(
            inputs=[
                _transforms.RepackTransform(
                    {
                        "observation/image": "observation.images.image",
                        "observation/wrist_image": "observation.images.image2",
                        "observation/state": "observation.state",
                        "actions": "action",
                        "prompt": "prompt",
                    }
                )
            ]
        )
        data_transforms = _transforms.Group(
            inputs=[libero_policy.LiberoInputs(model_type=model_config.model_type)],
            outputs=[libero_policy.LiberoOutputs()],
        )
        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=repack_transform,
            data_transforms=data_transforms,
            model_transforms=ModelTransformFactory()(model_config),
        )


@dataclasses.dataclass(frozen=True)
class TrainConfig:
    """Model, data, optimization, and checkpoint settings for one training run."""

    name: tyro.conf.Suppress[str]
    project_name: str = "openpi"
    exp_name: str = tyro.MISSING
    model: _model.BaseModelConfig = dataclasses.field(default_factory=pi0_config.Pi0AtomicConfig)
    weight_loader: weight_loaders.WeightLoader = dataclasses.field(default_factory=weight_loaders.NoOpWeightLoader)
    # Copy a dense action MLP into MoE expert_0 when initializing MoE from a non-MoE checkpoint.
    initialize_moe_from_dense: bool = True
    pytorch_weight_path: str | None = None
    pytorch_training_precision: Literal["bfloat16", "float32"] = "bfloat16"
    lr_schedule: _optimizer.LRScheduleConfig = dataclasses.field(default_factory=_optimizer.CosineDecaySchedule)
    optimizer: _optimizer.OptimizerConfig = dataclasses.field(default_factory=_optimizer.AdamW)
    ema_decay: float | None = 0.99
    freeze_filter: tyro.conf.Suppress[Filter] = dataclasses.field(default_factory=nnx.Nothing)
    data: DataConfigFactory = dataclasses.field(default_factory=LeRobotSkillDataConfig)
    assets_base_dir: str = "./assets"
    checkpoint_base_dir: str = "./checkpoints"
    seed: int = 42
    batch_size: int = 32
    num_workers: int = 16
    num_train_steps: int = 30_000
    log_interval: int = 100
    save_interval: int = 5000
    # Preserve checkpoints whose step is divisible by this period.
    keep_period: int | None = 10000
    overwrite: bool = False
    resume: bool = False
    wandb_enabled: bool = True
    policy_metadata: dict[str, Any] | None = None
    # Shard each model replica across this many devices; remaining devices form data-parallel replicas.
    fsdp_devices: int = 1

    @property
    def assets_dirs(self) -> pathlib.Path:
        return (pathlib.Path(self.assets_base_dir) / self.name).resolve()

    @property
    def checkpoint_dir(self) -> pathlib.Path:
        if not self.exp_name:
            raise ValueError("--exp_name must be set")
        return (pathlib.Path(self.checkpoint_base_dir) / self.name / self.exp_name).resolve()

    @property
    def trainable_filter(self) -> nnx.filterlib.Filter:
        return nnx.All(nnx.Param, nnx.Not(self.freeze_filter))

    def __post_init__(self) -> None:
        if self.resume and self.overwrite:
            raise ValueError("Cannot resume and overwrite at the same time.")


_CONFIGS = [
    TrainConfig(
        # Unadapted pi0.5 base evaluated through the same LIBERO transforms and
        # normalization used by the skill specialists.
        name="pi05_base_libero",
        model=pi0_config.Pi0Config(
            pi05=True,
            action_horizon=10,
            discrete_state_input=False,
        ),
        data=LeRobotSkillDataConfig(
            repo_id="libero_lerobot",
            assets=AssetsConfig(
                assets_dir="checkpoints/libero_7skills_bank/assets",
                asset_id="libero_40tasks_new",
            ),
            base_config=SkillFilteredDataConfig(
                prompt_from_task=False,
                action_sequence_keys=("action",),
            ),
        ),
        initialize_moe_from_dense=False,
    ),
    TrainConfig(
        # Pick-only dense fine-tuning configuration used for controlled ablations.
        name="pi05_libero_pick_full_ft",
        model=pi0_config.Pi0Config(
            pi05=True,
            action_horizon=10,
            discrete_state_input=False,
        ),
        data=LeRobotSkillDataConfig(
            repo_id="libero_lerobot",
            assets=AssetsConfig(
                assets_dir="assets",
                asset_id="libero_lerobot",
            ),
            base_config=SkillFilteredDataConfig(
                prompt_from_task=False,
                action_sequence_keys=("action",),
                annotation_json_path="data_split_json/libero_lerobot.json",
                skill="pick",
                require_action_chunk_in_skill=True,
                prompt_source="local",
                require_local_prompt_skill_match=True,
            ),
        ),
        batch_size=256,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(
            b1=0.9,
            b2=0.95,
            eps=1e-8,
            weight_decay=1e-10,
            clip_gradient_norm=1.0,
        ),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        initialize_moe_from_dense=False,
        num_workers=2,
        num_train_steps=30_000,
        log_interval=100,
        save_interval=1_000,
        keep_period=5_000,
    ),
    TrainConfig(
        # Shared dense policy over all annotated skills; sampling weights prevent
        # frequent pick/place segments from dominating training.
        name="pi05_base_all_skills_full_ft",
        model=pi0_config.Pi0Config(
            pi05=True,
            action_horizon=10,
            discrete_state_input=False,
        ),
        data=LeRobotSkillDataConfig(
            repo_id="libero_lerobot",
            assets=AssetsConfig(
                assets_dir="assets",
                asset_id="libero_lerobot",
            ),
            base_config=SkillFilteredDataConfig(
                prompt_from_task=False,
                action_sequence_keys=("action",),
                annotation_json_path="data_split_json/libero_lerobot.json",
                skill="all",
                require_action_chunk_in_skill=True,
                prompt_source="local",
                require_local_prompt_skill_match=True,
                skill_sampling_weights=(
                    ("pick", 0.30),
                    ("place", 0.30),
                    ("open", 0.133333),
                    ("close", 0.133333),
                    ("turn", 0.133334),
                ),
            ),
        ),
        batch_size=256,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(
            b1=0.9,
            b2=0.95,
            eps=1e-8,
            weight_decay=1e-10,
            clip_gradient_norm=1.0,
        ),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        initialize_moe_from_dense=False,
        num_workers=2,
        num_train_steps=30_000,
        log_interval=100,
        save_interval=1_000,
        keep_period=5_000,
    ),
    TrainConfig(
        # Standalone pick specialist with action-expert LoRA.
        name="pi05_base_pick_lora",
        model=pi0_config.Pi0Config(
            pi05=True,
            action_horizon=10,
            discrete_state_input=False,
            action_expert_variant="gemma_300m_lora",
        ),
        data=LeRobotSkillDataConfig(
            repo_id="libero_lerobot",
            assets=AssetsConfig(
                assets_dir="assets/pi05_base_pick_lora",
                asset_id="libero_lerobot",
            ),
            base_config=SkillFilteredDataConfig(
                prompt_from_task=False,
                action_sequence_keys=("action",),
                annotation_json_path="data_split_json/libero_lerobot.json",
                skill="pick",
                require_action_chunk_in_skill=True,
                prompt_source="local",
                require_local_prompt_skill_match=True,
            ),
        ),
        freeze_filter=nnx.Not(nnx_utils.PathRegex(r".*llm.*_1.*lora.*")),
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=500,
            peak_lr=5e-5,
            decay_steps=10_000,
            decay_lr=5e-6,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=None,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        initialize_moe_from_dense=False,
        batch_size=8,
        num_train_steps=10_000,
        save_interval=1_000,
        keep_period=5_000,
    ),
    TrainConfig(
        # Standard pi0.5 with LoRA in both the PaliGemma language trunk and action expert.
        # The SigLIP image encoder and all original dense weights remain frozen.
        name="pi05_base_pick_full_lora",
        model=pi0_config.Pi0Config(
            pi05=True,
            action_horizon=10,
            discrete_state_input=False,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
        ),
        data=LeRobotSkillDataConfig(
            repo_id="libero_lerobot",
            assets=AssetsConfig(
                assets_dir="assets/pi05_base_pick_lora",
                asset_id="libero_lerobot",
            ),
            base_config=SkillFilteredDataConfig(
                prompt_from_task=False,
                action_sequence_keys=("action",),
                annotation_json_path="data_split_json/libero_lerobot.json",
                skill="pick",
                require_action_chunk_in_skill=True,
                prompt_source="local",
                require_local_prompt_skill_match=True,
            ),
        ),
        freeze_filter=nnx.Not(nnx_utils.PathRegex(r".*lora.*")),
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=500,
            peak_lr=2e-5,
            decay_steps=10_000,
            decay_lr=2e-6,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=None,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        initialize_moe_from_dense=False,
        batch_size=1,
        num_train_steps=10_000,
        save_interval=1_000,
        keep_period=5_000,
    ),
]

# Generic aliases used by scripts/train_pi05_skill_lora.py. Keep the original
# pick-named configs so existing pick checkpoints and serving commands remain valid.
_CONFIGS.extend(
    [
        dataclasses.replace(
            next(config for config in _CONFIGS if config.name == "pi05_base_pick_lora"),
            name="pi05_base_skill_lora",
        ),
        dataclasses.replace(
            next(config for config in _CONFIGS if config.name == "pi05_base_pick_full_lora"),
            name="pi05_base_skill_full_lora",
        ),
    ]
)

# Inference-only template for named action-expert LoRA banks. The positive
# placeholder enables the bank layout; building/serving MUST resolve the actual
# adapter count from expert_manifest.json before constructing/loading the model.
_skill_lora_config = next(config for config in _CONFIGS if config.name == "pi05_base_skill_lora")
_CONFIGS.append(
    dataclasses.replace(
        _skill_lora_config,
        name="pi05_base_skill_lora_bank",
        model=dataclasses.replace(_skill_lora_config.model, lora_bank_size=1),
    )
)

if len({config.name for config in _CONFIGS}) != len(_CONFIGS):
    raise ValueError("Config names must be unique.")
_CONFIGS_DICT = {config.name: config for config in _CONFIGS}


def cli() -> TrainConfig:
    return tyro.extras.overridable_config_cli({k: (k, v) for k, v in _CONFIGS_DICT.items()})


def get_config(config_name: str) -> TrainConfig:
    if config_name not in _CONFIGS_DICT:
        closest = difflib.get_close_matches(config_name, _CONFIGS_DICT.keys(), n=1, cutoff=0.0)
        closest_str = f" Did you mean '{closest[0]}'? " if closest else ""
        raise ValueError(f"Config '{config_name}' not found.{closest_str}")

    return _CONFIGS_DICT[config_name]
