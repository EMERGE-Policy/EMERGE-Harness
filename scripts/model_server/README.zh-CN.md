# 模型服务

[English](README.md)

EMERGE-Harness 使用三个本地服务：OpenPI LoRA bank、VGGT 和 SAM3。完成根目录 [README](../../README.zh-CN.md) 中的环境与 checkpoint 准备后，在仓库根目录启动服务。

## 启动

```bash
conda activate EmergeHarness

PERCEPTION_ENV=EmergeHarness \
OPENPI_PYTHON="$PWD/training/vla/.venv/bin/python" \
OPENPI_CONFIG=pi05_base_skill_lora_bank \
OPENPI_CHECKPOINT="$PWD/checkpoints/libero_7skills_bank" \
VGGT_CHECKPOINT="$PWD/checkpoints/vggt/model.pt" \
SAM3_CHECKPOINT="$PWD/checkpoints/sam3/sam3.pt" \
OPENPI_GPU=0 VGGT_GPU=1 SAM3_GPU=2 \
OPENPI_PORT=8000 VGGT_PORT=8001 SAM3_PORT=8002 \
XLA_PYTHON_CLIENT_PREALLOCATE=false \
bash scripts/model_server/start_external_model_servers.sh \
  --services openpi,vggt,sam3
```

修改 GPU、端口或 checkpoint 时覆盖对应环境变量。按 `Ctrl+C` 会停止该启动器管理的全部服务。

## 健康检查

```bash
curl --fail --noproxy '*' http://127.0.0.1:8000/healthz
curl --fail --noproxy '*' http://127.0.0.1:8001/healthz
curl --fail --noproxy '*' http://127.0.0.1:8002/healthz
```

| 服务 | 默认端口 |
|---|---:|
| OpenPI | 8000 |
| VGGT | 8001 |
| SAM3 | 8002 |

HTTP 200 且 `status=ready` 后再运行评测。启动期间可能先返回 HTTP 503 和 `status=starting`。

## 并发与显存

服务默认 batch size 为 1。多 worker 评测可设置：

```bash
export OPENPI_MAX_BATCH_SIZE=4
export VGGT_MAX_BATCH_SIZE=4
export SAM3_MAX_BATCH_SIZE=4
export VGGT_BATCH_WAIT_MS=10
export SAM3_BATCH_WAIT_MS=10
```

设置后重新执行完整服务启动命令。

| 服务 | Batch size | 等待时间 |
|---|---|---|
| OpenPI | `OPENPI_MAX_BATCH_SIZE` | `OPENPI_BATCH_WAIT_MS` |
| VGGT | `VGGT_MAX_BATCH_SIZE` | `VGGT_BATCH_WAIT_MS` |
| SAM3 | `SAM3_MAX_BATCH_SIZE` | `SAM3_BATCH_WAIT_MS` |

SAM3 内部显存可通过以下变量控制：

- `SAM3_MICROBATCH_VIEWS`：每次 forward 的图像数，默认 2；
- `SAM3_MICROBATCH_PROMPTS`：每张图的文本查询数，默认 2；
- `SAM3_OOM_RETRIES`：OOM 恢复预算，默认 8。

显存不足时先将两个 microbatch 设为 1，再降低 worker 或服务 batch。

## LIBERO-Plus

Plus 扰动视角可启用有限 VGGT 几何恢复：

```bash
export VGGT_VIEW_RECOVERY=1
```

设置后重新执行完整服务启动命令。Standard 评测保持 `VGGT_VIEW_RECOVERY=0`。

## 参数

常用变量：

| 变量 | 默认值 |
|---|---|
| `OPENPI_PYTHON` | `training/vla/.venv/bin/python` |
| `PERCEPTION_ENV` | `EmergeHarness` |
| `OPENPI_CHECKPOINT` | `checkpoints/libero_7skills_bank` |
| `VGGT_CHECKPOINT` | `checkpoints/vggt/model.pt` |
| `SAM3_CHECKPOINT` | `checkpoints/sam3/sam3.pt` |
| `OPENPI_GPU` / `VGGT_GPU` / `SAM3_GPU` | `0` / `1` / `2` |
| `OPENPI_PORT` / `VGGT_PORT` / `SAM3_PORT` | `8000` / `8001` / `8002` |

完整参数见：

```bash
bash scripts/model_server/start_external_model_servers.sh --help
```
