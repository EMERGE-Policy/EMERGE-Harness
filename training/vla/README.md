# LIBERO Training and LoRA Bank Construction

Pipeline: LIBERO HDF5 demonstrations and skill annotations → LeRobot v2.1 dataset → shared dense full fine-tuning → action-expert LoRA training → bank construction → profile configuration and routing validation.

The default skills are `close`, `insert`, `open`, `pick`, `place`, `push`, and `turn`. Custom skill labels must use lowercase identifiers; `all` is reserved for shared dense training.

## 1. Environment and Paths

Enter `training/vla` from the repository root.

```bash
cd training/vla
GIT_LFS_SKIP_SMUDGE=1 uv sync --frozen --python 3.11

TRAIN_PYTHON=./.venv/bin/python
HDF5_ROOT=./datasets/libero_official_hdf5
DATASET_ROOT=./datasets/libero_40tasks_new_v21
BASE_CHECKPOINT=./checkpoints/pi05_base
CHECKPOINT_BASE=./checkpoints
ASSET_ID=libero_40tasks_new
STAGE1_RUN=allskills_custom_fullft_20k_v1

export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
mkdir -p logs
set -o pipefail
```

`uv sync` creates `training/vla/.venv` from `uv.lock`. All subsequent steps use this environment.

## 2. Prepare Input Resources

The skill annotations are provided in `data_split_json/libero_40tasks`. Dataset conversion additionally requires the official LIBERO demonstrations and the OpenPI pi0.5 base checkpoint.

### LIBERO demonstrations

Download the official LIBERO demonstrations to `$HDF5_ROOT`:

```bash
LIBERO_ROOT="$PWD/../../third_party/openpi/third_party/libero"

PYTHONPATH="$LIBERO_ROOT" \
"$TRAIN_PYTHON" "$LIBERO_ROOT/benchmark_scripts/download_libero_datasets.py" \
  --datasets all \
  --download-dir "$HDF5_ROOT"
```

The four suites used here must each contain ten task-level HDF5 files:

```text
datasets/libero_official_hdf5/
├── libero_spatial/*_demo.hdf5
├── libero_object/*_demo.hdf5
├── libero_goal/*_demo.hdf5
└── libero_10/*_demo.hdf5
```

Check the downloaded files before conversion:

```bash
for SUITE in libero_spatial libero_object libero_goal libero_10; do
  COUNT=$(find "$HDF5_ROOT/$SUITE" -maxdepth 1 -type f -name '*_demo.hdf5' | wc -l)
  [[ "$COUNT" -eq 10 ]] || { echo "$SUITE: expected 10 HDF5 files, found $COUNT"; exit 1; }
done
```

### pi0.5 base checkpoint

Download the official fine-tuning checkpoint from `gs://openpi-assets/checkpoints/pi05_base` through OpenPI's cache-aware downloader, then copy it to the path used below:

```bash
PI05_SOURCE=$(
  "$TRAIN_PYTHON" - <<'PY'
from openpi.shared import download
print(download.maybe_download("gs://openpi-assets/checkpoints/pi05_base"))
PY
)

[[ ! -e "$BASE_CHECKPOINT" ]] || { echo "$BASE_CHECKPOINT already exists"; exit 1; }
mkdir -p "$(dirname "$BASE_CHECKPOINT")"
cp -a "$PI05_SOURCE" "$BASE_CHECKPOINT"
```

The resulting checkpoint must contain its parameter tree:

```text
checkpoints/pi05_base/
└── params/
```

Verify both input resources:

```bash
test -d "$BASE_CHECKPOINT/params"
test -d data_split_json/libero_40tasks
```

## 3. Convert the Dataset

The converter reads official HDF5 demonstrations and per-trajectory annotations from `data_split_json/libero_40tasks`. It produces a LeRobot v2.1 dataset, `annotations.json`, shared normalization statistics, and a conversion report.

Each segment in `annotations.json` contains `start_frame`, `end_frame`, `primary_action_verb`, and `local_instruction`. The full task instruction is stored as the episode-level `source_task`. Local prompting requires `local_instruction`; full-task prompting also requires `source_task`.

```bash
CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu \
"$TRAIN_PYTHON" -u scripts/convert_libero_hdf5.py \
  --hdf5-root "$HDF5_ROOT" \
  --annotations-dir data_split_json/libero_40tasks \
  --output-root "$DATASET_ROOT" \
  --repo-id "$ASSET_ID" \
  --allow-pending-validation \
  2>&1 | tee logs/convert_libero.log
```

The output directory must be new. Continue only after `conversion_report.json` reports `completed=true`. Remove `--allow-pending-validation` when using fully reviewed annotations; use `--validate-only` to validate without converting.

## 4. Stage 1: Shared Dense Full Fine-Tuning

Set `TRAIN_GPUS` to four available GPUs, for example `export TRAIN_GPUS=0,1,2,3`. The initial dry run validates data loading but does not validate training memory requirements. Remove `--dry-run` to start training.

```bash
export CUDA_VISIBLE_DEVICES="${TRAIN_GPUS:?Set four available GPUs}"

"$TRAIN_PYTHON" -u scripts/train_pi05_all_skills_full_ft.py \
  --dataset-root "$DATASET_ROOT" \
  --annotations "$DATASET_ROOT/annotations.json" \
  --base-checkpoint "$BASE_CHECKPOINT" \
  --norm-assets "$DATASET_ROOT/assets" \
  --asset-id "$ASSET_ID" --repo-id "$ASSET_ID" \
  --skill all --prompt-source local \
  --skill-sampling balanced \
  --batch-size 16 --fsdp-devices 4 --num-workers 1 \
  --steps 20000 --warmup-steps 1000 \
  --peak-lr 3e-5 --final-lr 3e-6 --decay-steps 20000 \
  --ema --ema-decay 0.999 \
  --save-interval 5000 --keep-period 5000 \
  --log-interval 50 --seed 42 --no-wandb \
  --exp-name "$STAGE1_RUN" \
  --checkpoint-base-dir "$CHECKPOINT_BASE" \
  --dry-run
```

Replace `--no-wandb` with `--wandb` to enable Weights & Biases logging.

## 5. Stage 2: Per-Skill Action-Expert LoRA

Initialize every expert from the same dense checkpoint and reuse its normalization statistics.

```bash
DENSE_CHECKPOINT="$CHECKPOINT_BASE/pi05_base_all_skills_full_ft/$STAGE1_RUN/19999"
SKILLS=(close insert open pick place push turn)
EXTRA_ARGS=(--dry-run)
LORA_STEPS=2000
LORA_WARMUP=100

for SKILL_NAME in "${SKILLS[@]}"; do
  RUN_NAME="${SKILL_NAME}_lora_custom_v1"
  "$TRAIN_PYTHON" -u scripts/train_pi05_skill_lora.py \
    --skill "$SKILL_NAME" \
    --dataset-root "$DATASET_ROOT" \
    --annotations "$DATASET_ROOT/annotations.json" \
    --base-checkpoint "$DENSE_CHECKPOINT" \
    --norm-assets "$DENSE_CHECKPOINT/assets" \
    --asset-id "$ASSET_ID" --repo-id "$ASSET_ID" \
    --lora-scope action-expert --prompt-source local \
    --batch-size 16 --fsdp-devices 4 --num-workers 1 \
    --steps "$LORA_STEPS" --warmup-steps "$LORA_WARMUP" \
    --peak-lr 2e-5 --final-lr 2e-6 \
    --save-interval 500 --log-interval 50 \
    --seed 42 --no-wandb \
    --exp-name "$RUN_NAME" \
    --checkpoint-base-dir "$CHECKPOINT_BASE" \
    "${EXTRA_ARGS[@]}" \
    2>&1 | tee "logs/${RUN_NAME}.log" || break
done
```

After the dry run passes, set `EXTRA_ARGS=()` to start training. Expert checkpoints are written under `checkpoints/pi05_base_skill_lora/<RUN_NAME>/`; use the checkpoint step that was actually saved.

## 6. Build the Bank

Each `--expert skill=checkpoint` argument adds one expert and must reference an existing checkpoint.

```bash
EXPERT_ARGS=()
FINAL_STEP=$((LORA_STEPS - 1))
for SKILL_NAME in "${SKILLS[@]}"; do
  EXPERT_ARGS+=(--expert \
    "${SKILL_NAME}=$CHECKPOINT_BASE/pi05_base_skill_lora/${SKILL_NAME}_lora_custom_v1/$FINAL_STEP")
done
BANK_OUTPUT="$CHECKPOINT_BASE/pi05_base_skill_lora_bank/custom_v1"

CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu \
"$TRAIN_PYTHON" -u scripts/build_pi05_skill_lora_bank.py \
  --base-checkpoint "$DENSE_CHECKPOINT" \
  --asset-id "$ASSET_ID" \
  "${EXPERT_ARGS[@]}" \
  --output "$BANK_OUTPUT"

# Verify the saved bank.
CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu \
"$TRAIN_PYTHON" -u scripts/build_pi05_skill_lora_bank.py \
  "${EXPERT_ARGS[@]}" --output "$BANK_OUTPUT" --verify-only
```

The output contains `params/`, `assets/`, and `expert_manifest.json`. Bank construction and verification run on CPU and require sufficient host memory. Use `--output "$BANK_OUTPUT" --policy-load-only` for a full policy loading check.

## 7. Integrate the Bank

`expert_manifest.json` defines the available experts and adapter mapping. The evaluation profile's `vla-skills` block defines the corresponding semantics, preconditions, completion criteria, and recovery rules. Every loaded expert requires a matching `bank_skill` entry.

The default profiles are [LIBERO](../../robot/profiles/libero_mujoco.md) and [LIBERO-Plus](../../robot/profiles/libero_plus_mujoco.md). Restart OpenPI and the evaluator after changing the bank or profile.

Related guides:

- [Model services](../../scripts/model_server/README.md)
- [LIBERO Standard evaluation](../../scripts/Libero_eval/README.md)
- [LIBERO-Plus evaluation](../../scripts/LiberoPlus_eval/README.md)

Run each script with `--help` for the complete option list. Licenses: [Apache 2.0](LICENSE) and [Gemma terms](LICENSE_GEMMA.txt).
