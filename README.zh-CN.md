# EMERGE-Harness

[English](README.md)

EMERGE-Harness 是面向机器人操作任务的技能路由框架，支持 LIBERO / LIBERO-Plus Agent 评测、轨迹采集与自动评审，以及数据转换、两阶段训练和 LoRA 专家 bank 服务。

默认配置包含七个 LIBERO 技能专家：`close`、`insert`、`open`、`pick`、`place`、`push` 和 `turn`。所有专家共享同一 dense 主干和归一化统计，Agent 根据当前操作阶段选择对应 adapter。

- 训练与自定义技能：[training/vla/README.zh-CN.md](training/vla/README.zh-CN.md)
- Standard 评测：[scripts/Libero_eval/README.zh-CN.md](scripts/Libero_eval/README.zh-CN.md)
- Plus 评测：[scripts/LiberoPlus_eval/README.zh-CN.md](scripts/LiberoPlus_eval/README.zh-CN.md)
- 模型服务：[scripts/model_server/README.zh-CN.md](scripts/model_server/README.zh-CN.md)
- 采集与评审：[docs/agent_data_collection.md](docs/agent_data_collection.md)

## 1. 获取代码

```bash
git clone https://github.com/EMERGE-Policy/EMERGE-Harness.git
cd EMERGE-Harness

git submodule sync --recursive
GIT_LFS_SKIP_SMUDGE=1 git submodule update --init \
  third_party/sam3 third_party/vggt third_party/libero_plus \
  third_party/imagemagick_env third_party/openpi
GIT_LFS_SKIP_SMUDGE=1 git -C third_party/openpi \
  submodule update --init third_party/libero
```

## 2. 安装环境

Agent、感知服务和评测使用主环境：

```bash
conda create -n EmergeHarness python=3.12 -y
conda activate EmergeHarness
python -m pip install --upgrade pip wheel "setuptools<82"
python -m pip install uv

python -m pip install \
  -e ".[libero]" \
  -e third_party/vggt \
  -e third_party/sam3 \
  -e training/vla/packages/openpi-client

python -m pip check
```

OpenPI 训练和 bank 服务使用由 uv 管理的项目内环境 `training/vla/.venv`：

```bash
cd training/vla
GIT_LFS_SKIP_SMUDGE=1 uv sync --frozen --python 3.11
.venv/bin/python -c "import openpi, jax; print(openpi.__file__); print(jax.devices())"
cd ../..
```

## 3. 准备模型与资源

### LoRA bank

将与代码版本匹配的完整 LoRA bank 放置于：

```text
checkpoints/libero_7skills_bank/
├── params/
├── assets/
│   └── libero_40tasks_new/norm_stats.json
└── expert_manifest.json
```

`params/`、`assets/` 和 `expert_manifest.json` 必须来自同一个发布版本。

### VGGT 与 SAM3

```bash
uv tool install huggingface_hub  # 已安装 hf 时可跳过
hf auth login
hf download facebook/VGGT-1B model.pt --local-dir checkpoints/vggt
hf download facebook/sam3 sam3.pt --local-dir checkpoints/sam3
```

SAM3 是 gated 模型，需要先获得官方访问权限。

### 仿真资源

Standard LIBERO 位于 `third_party/openpi/third_party/libero`。若任务资源仍是 LFS 指针，按该子模块说明执行 Git LFS 下载。

LIBERO-Plus 还需要官方 assets 和 ImageMagick 环境：

```bash
hf download Sylvest/LIBERO-plus assets.zip \
  --repo-type dataset \
  --local-dir datasets/libero_plus_download

unzip -q datasets/libero_plus_download/assets.zip \
  -d datasets/libero_plus_download/unpacked
```

找到解压出来的 `assets/`（压缩包可能包含多层前缀），将其放到 `third_party/libero_plus/libero/libero/assets/`，然后安装 ImageMagick：

```bash
bash third_party/imagemagick_env/install.sh
```

## 4. 配置 Agent

复制配置模板：

```bash
cp -n dev/agent.example.json dev/agent.local.json
```

在 `dev/agent.local.json` 中填写 Provider、准确的模型 ID、API base URL 和 API key。主 Agent 和评审子 Agent 共用这个模型，因此它需要支持图像输入和工具调用。

## 5. 启动模型服务

如果同级的 `EMERGE-MoE` 已有权重，可以在 Harness 根目录直接引用：

```bash
export OPENPI_CHECKPOINT="$PWD/../EMERGE-MoE/checkpoints/libero40-7skills-5k-latest"
export VGGT_CHECKPOINT="$PWD/../EMERGE-MoE/checkpoints/vggt/model.pt"
export SAM3_CHECKPOINT="$PWD/../EMERGE-MoE/checkpoints/sam3/sam3.pt"
```

选择空闲 GPU 启动服务。未设置上述变量时，脚本使用第 3 节的默认权重路径：

```bash
conda activate EmergeHarness

OPENPI_GPU=0 VGGT_GPU=1 SAM3_GPU=2 \
  bash scripts/model_server/start_external_model_servers.sh --services openpi,vggt,sam3
```

在另一个终端检查三个服务：

```bash
curl --noproxy '*' http://127.0.0.1:8000/healthz
curl --noproxy '*' http://127.0.0.1:8001/healthz
curl --noproxy '*' http://127.0.0.1:8002/healthz
```

全部返回 ready 后再启动评测。更换 checkpoint 后必须重启 OpenPI 服务。

## 6. 单任务采集验证

在仓库根目录激活 `EmergeHarness` 后运行。`--collect` 开启 VLA 片段采集和自动评审。片段通过评审且仿真判定整个任务成功后，才进入训练目录。仅评测时去掉 `--collect`。

### Standard LIBERO

```bash
MUJOCO_GL=egl python scripts/Libero_eval/eval_libero_agent.py \
  --agent-config dev/agent.local.json \
  --suite libero_object --task-ids 0 --seed 7 \
  --collect --record-video \
  --output-dir artifacts/libero_agent_eval/smoke
```

### LIBERO-Plus

```bash
MUJOCO_GL=egl python scripts/LiberoPlus_eval/eval_libero_plus_agent.py \
  --agent-config dev/agent.local.json \
  --dimension camera_viewpoints --count 1 --seed 7 \
  --collect --record-video \
  --output-dir artifacts/libero_plus_agent_eval/smoke
```

在 `results.jsonl` 查看任务结果，在 `collection/clips/` 查看保留的 HDF5、标注和预览。采集目录默认为 `<output-dir>/collection`，可用 `--collect-root` 指定。Standard 示例产出片段后，可验证训练输入：

```bash
COLLECTION=artifacts/libero_agent_eval/smoke/collection
training/vla/.venv/bin/python training/vla/scripts/convert_libero_hdf5.py \
  --hdf5-root "$COLLECTION/train/hdf5" \
  --annotations-dir "$COLLECTION/train/annotations" \
  --suites libero_object --validate-only
```

要实际转换为 LeRobot，将 `--validate-only` 换成 `--repo-id libero_collected --output-root <新目录>`；其他采集任务的 `--suites` 按 `train/annotations/` 中的实际目录填写。

中断后使用相同参数和输出目录追加 `--resume`。

## 7. 训练与 bank 构建

训练采用两阶段流程：

1. 使用全部保留的技能片段微调共享 dense 策略；
2. 冻结共享参数，为每个技能分别训练 action-expert LoRA；
3. 验证所有专家的共享参数和归一化统计一致后，构建 LoRA bank；
4. 在 manifest 和 robot profile 中配置技能路由与完成条件。

完整的数据转换、两阶段训练与 bank 构建流程见 [训练与技能配置指南](training/vla/README.zh-CN.md)。
