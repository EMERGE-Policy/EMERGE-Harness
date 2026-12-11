# EMERGE-Harness

[简体中文](README.zh-CN.md)

EMERGE-Harness is a skill-routed framework for robotic manipulation. It provides agent-based evaluation and reviewed trajectory collection on LIBERO and LIBERO-Plus, plus data conversion, two-stage policy training, and LoRA expert bank serving.

The default configuration includes seven LIBERO experts: `close`, `insert`, `open`, `pick`, `place`, `push`, and `turn`. All experts share the same dense backbone and normalization statistics. At runtime, the agent selects the appropriate adapter for the current manipulation phase.

- Training and custom skills: [training/vla/README.md](training/vla/README.md)
- LIBERO Standard evaluation: [scripts/Libero_eval/README.md](scripts/Libero_eval/README.md)
- LIBERO-Plus evaluation: [scripts/LiberoPlus_eval/README.md](scripts/LiberoPlus_eval/README.md)
- Model services: [scripts/model_server/README.md](scripts/model_server/README.md)
- Trajectory collection and review: [scripts/trajectory_collection/README.md](scripts/trajectory_collection/README.md)

## 1. Clone the Repository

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

## 2. Install the Environments

The main environment runs the agent, perception services, and evaluation tools:

```bash
conda create -n EmergeHarness python=3.12 -y
conda activate EmergeHarness
export PYTHONNOUSERSITE=1
python -m pip install --upgrade pip wheel "setuptools<82"
python -m pip install uv

python -m pip install \
  -e ".[libero]" \
  -e third_party/vggt \
  -e third_party/sam3 \
  -e training/vla/packages/openpi-client

python -m pip check
```

OpenPI training and bank serving use the uv-managed environment at `training/vla/.venv`:

```bash
cd training/vla
GIT_LFS_SKIP_SMUDGE=1 uv sync --frozen --python 3.11
.venv/bin/python -c "import openpi, jax; print(openpi.__file__); print(jax.devices())"
cd ../..
```

## 3. Prepare Models and Assets

### LoRA Expert Bank

Place a complete LoRA bank compatible with the current code at:

```text
checkpoints/libero_7skills_bank/
├── params/
├── assets/
│   └── libero_40tasks_new/norm_stats.json
└── expert_manifest.json
```

The `params/`, `assets/`, and `expert_manifest.json` entries must come from the same release.

### VGGT and SAM3

```bash
uv tool install huggingface_hub  # Skip if the hf command is already available.
hf auth login
hf download facebook/VGGT-1B model.pt --local-dir checkpoints/vggt
hf download facebook/sam3 sam3.pt --local-dir checkpoints/sam3
```

SAM3 is a gated model and requires access approval from its publisher.

### Simulation Assets

LIBERO Standard is located at `third_party/openpi/third_party/libero`. If its task assets remain Git LFS pointers, fetch them according to the submodule documentation.

LIBERO-Plus additionally requires its official asset bundle and the isolated ImageMagick environment:

```bash
hf download Sylvest/LIBERO-plus assets.zip \
  --repo-type dataset \
  --local-dir datasets/libero_plus_download

unzip -q datasets/libero_plus_download/assets.zip \
  -d datasets/libero_plus_download/unpacked
```

Move the extracted `assets/` directory, which may be nested inside the archive, to `third_party/libero_plus/libero/libero/assets/`. Then install ImageMagick:

```bash
bash third_party/imagemagick_env/install.sh
```

## 4. Configure the Agent

Copy the configuration template:

```bash
cp -n dev/agent.example.json dev/agent.local.json
```

Set the provider, exact model ID, API base URL, and API key in `dev/agent.local.json`. The selected model must support image inputs and tool calling.

## 5. Start the Model Services

The following example starts OpenPI, VGGT, and SAM3 on GPUs 0, 1, and 2 using the repository-local paths from Section 3:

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

Check all three services from another terminal:

```bash
curl --noproxy '*' http://127.0.0.1:8000/healthz
curl --noproxy '*' http://127.0.0.1:8001/healthz
curl --noproxy '*' http://127.0.0.1:8002/healthz
```

Begin evaluation only after all services report `ready`. Restart OpenPI after changing the checkpoint.

## 6. Run a Minimal Evaluation

Run all commands from the repository root with the `EmergeHarness` environment active.

### LIBERO Standard

```bash
MUJOCO_GL=egl python scripts/Libero_eval/eval_libero_agent.py \
  --agent-config dev/agent.local.json \
  --driver-config dev/libero_agent_eval.json \
  --profile-path robot/profiles/libero_mujoco.md \
  --suite libero_object \
  --task-ids 0 \
  --trials-per-task 1 \
  --workers 1 \
  --seed 7 \
  --record-video \
  --output-dir artifacts/libero_agent_eval/smoke
```

### LIBERO-Plus

```bash
MUJOCO_GL=egl python scripts/LiberoPlus_eval/eval_libero_plus_agent.py \
  --agent-config dev/agent.local.json \
  --driver-config dev/libero_plus_eval.json \
  --profile-path robot/profiles/libero_plus_mujoco.md \
  --dimension camera_viewpoints \
  --count 1 \
  --trials-per-task 1 \
  --workers 1 \
  --seed 7 \
  --record-video \
  --output-dir artifacts/libero_plus_agent_eval/smoke
```

Each output directory contains `evaluation_plan.json`, `results.jsonl`, `summary.json`, per-episode logs, and optional videos.

To resume an interrupted run, repeat the same command and output directory with `--resume`.

## 7. Collect Reviewed Trajectories (Optional)

Add `--collect` to either evaluation command to record VLA phases and submit them for automatic review. Retained clips enter the training view only after the simulator confirms task success. The collection root defaults to `<output-dir>/collection` and can be changed with `--collect-root`.

See [Trajectory collection and review](scripts/trajectory_collection/README.md) for the collection layout and training-data conversion workflow.

## 8. Train and Build a Bank

Training follows a two-stage procedure:

1. Fine-tune a shared dense policy on all retained skill segments.
2. Freeze the shared parameters and train one action-expert LoRA adapter per skill.
3. Verify that all experts share identical dense parameters and normalization statistics, then build the LoRA bank.
4. Configure skill routing and completion criteria in the manifest and robot profile.

See the [training guide](training/vla/README.md) for data conversion, two-stage training, and bank construction.
