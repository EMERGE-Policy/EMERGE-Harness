# LIBERO 训练与 LoRA bank

[English](README.md)

训练流程：LIBERO HDF5 与技能标注 → LeRobot v2.1 数据集 → 共享 dense Full FT
→ action-expert LoRA → bank 构建 → profile 配置与路由检查。

默认技能为 `close`、`insert`、`open`、`pick`、`place`、`push` 和 `turn`。
自定义技能使用小写标识符；`all` 保留给共享 dense 训练。

## 1. 环境与路径

从仓库根目录进入 `training/vla`。原始 HDF5 放在 `datasets/libero_official_hdf5`，
基座模型放在 `checkpoints/pi05_base`（含 `params/`）。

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

`uv sync` 根据 `uv.lock` 创建 `training/vla/.venv`，后续步骤均使用该环境。

## 2. 转换数据

转换器读取官方 HDF5 和 `data_split_json/libero_40tasks` 逐轨迹标注，生成 LeRobot v2.1
数据、`annotations.json`、共享归一化统计和转换报告。
`annotations.json` 的每个片段只包含 `start_frame`、`end_frame`、`primary_action_verb` 和 `local_instruction`；完整任务描述保存在 episode 层的 `source_task`。局部指令模式必须提供 `local_instruction`，完整任务模式还必须提供 `source_task`。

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

输出目录必须为新目录；确认 `conversion_report.json` 中 `completed=true` 后再训练。
仅使用已审核标注时删除 `--allow-pending-validation`；`--validate-only` 可只做校验。

## 3. Stage 1：共享 dense Full FT

先设置 `TRAIN_GPUS` 为四张可用卡，例如确认空闲后执行 `export TRAIN_GPUS=0,1,2,3`。
下列参数是起步示例；dry-run 只检查数据，不验证训练显存。通过后删除 `--dry-run` 正式训练。

```bash
export CUDA_VISIBLE_DEVICES="${TRAIN_GPUS:?请先指定四张可用GPU}"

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

通过 dry-run 后删除 `--dry-run` 正式训练；需要 W&B 时将 `--no-wandb` 改为 `--wandb`。

## 4. Stage 2：逐技能 action-expert LoRA

所有专家从同一个 dense checkpoint 初始化，并复用对应的归一化统计。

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

通过 dry-run 后设置 `EXTRA_ARGS=()` 正式训练。专家输出位于
`checkpoints/pi05_base_skill_lora/<RUN_NAME>/`；checkpoint step 以实际保存目录为准。

## 5. 构建 bank

每个 `--expert 技能=checkpoint` 添加一个专家；路径应指向实际保存的 checkpoint。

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

# 校验保存后的 bank
CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu \
"$TRAIN_PYTHON" -u scripts/build_pi05_skill_lora_bank.py \
  "${EXPERT_ARGS[@]}" --output "$BANK_OUTPUT" --verify-only
```

输出包括 `params/`、`assets/`、`expert_manifest.json`；加载时自动读取技能映射和 bank 数量。
构建/校验使用 CPU，仍需足够主机内存。可再用 `--output "$BANK_OUTPUT" --policy-load-only` 检查完整 Policy 加载。
接下来配置 profile：manifest 决定可用专家，profile 决定技能语义与完成条件。

## 6. 接入 bank

`expert_manifest.json` 定义可用专家及 adapter 映射；评测 profile 的 `vla-skills`
区块定义对应技能的语义、前置条件、完成条件和恢复规则。每个已加载专家都需要匹配的
`bank_skill` 条目。

默认配置见 [LIBERO profile](../../robot/profiles/libero_7skills_mujoco.md) 和
[LIBERO-Plus profile](../../robot/profiles/libero_plus_mujoco.md)。修改 bank 或 profile 后重启
OpenPI 和评测进程。

服务与评测入口：

- [模型服务](../../scripts/model_server/README.zh-CN.md)
- [LIBERO](../../scripts/Libero_eval/README.zh-CN.md)
- [LIBERO-Plus](../../scripts/LiberoPlus_eval/README.zh-CN.md)

各脚本的完整参数见 `--help`。许可证：[Apache 2.0](LICENSE)、[Gemma 条款](LICENSE_GEMMA.txt)。
