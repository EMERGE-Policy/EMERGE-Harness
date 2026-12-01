# Model Services

EMERGE-Harness uses three local services: the OpenPI LoRA bank, VGGT, and SAM3. Complete the environment and checkpoint setup in the root [README](../../README.md), then start the services from the repository root.

## Start the Services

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

Override the corresponding environment variables to change GPUs, ports, or checkpoints. Pressing `Ctrl+C` stops every service managed by this launcher.

## Health Checks

```bash
curl --fail --noproxy '*' http://127.0.0.1:8000/healthz
curl --fail --noproxy '*' http://127.0.0.1:8001/healthz
curl --fail --noproxy '*' http://127.0.0.1:8002/healthz
```

| Service | Default port |
|---|---:|
| OpenPI | 8000 |
| VGGT | 8001 |
| SAM3 | 8002 |

Begin evaluation after every endpoint returns HTTP 200 with `status=ready`. During startup, an endpoint may return HTTP 503 with `status=starting`.

## Concurrency and Memory

Each service defaults to a batch size of 1. For multi-worker evaluation, configure batching before starting the services:

```bash
export OPENPI_MAX_BATCH_SIZE=4
export VGGT_MAX_BATCH_SIZE=4
export SAM3_MAX_BATCH_SIZE=4
export VGGT_BATCH_WAIT_MS=10
export SAM3_BATCH_WAIT_MS=10
```

| Service | Batch size | Collection delay |
|---|---|---|
| OpenPI | `OPENPI_MAX_BATCH_SIZE` | `OPENPI_BATCH_WAIT_MS` |
| VGGT | `VGGT_MAX_BATCH_SIZE` | `VGGT_BATCH_WAIT_MS` |
| SAM3 | `SAM3_MAX_BATCH_SIZE` | `SAM3_BATCH_WAIT_MS` |

SAM3 memory usage can be adjusted with:

- `SAM3_MICROBATCH_VIEWS`: image inputs per forward pass; default 2;
- `SAM3_MICROBATCH_PROMPTS`: text queries per image input; default 2;
- `SAM3_OOM_RETRIES`: bounded OOM recovery budget; default 8.

If memory is insufficient, first set both microbatch values to 1, then reduce the worker count or service batch size.

## LIBERO-Plus

Enable bounded VGGT geometry recovery for perturbed Plus viewpoints with:

```bash
export VGGT_VIEW_RECOVERY=1
```

Restart the complete service stack after setting the variable. Keep `VGGT_VIEW_RECOVERY=0` for LIBERO Standard evaluation.

## Configuration Reference

| Variable | Default |
|---|---|
| `OPENPI_PYTHON` | `training/vla/.venv/bin/python` |
| `PERCEPTION_ENV` | `EmergeHarness` |
| `OPENPI_CHECKPOINT` | `checkpoints/libero_7skills_bank` |
| `VGGT_CHECKPOINT` | `checkpoints/vggt/model.pt` |
| `SAM3_CHECKPOINT` | `checkpoints/sam3/sam3.pt` |
| `OPENPI_GPU` / `VGGT_GPU` / `SAM3_GPU` | `0` / `1` / `2` |
| `OPENPI_PORT` / `VGGT_PORT` / `SAM3_PORT` | `8000` / `8001` / `8002` |

View the complete option list with:

```bash
bash scripts/model_server/start_external_model_servers.sh --help
```
