# LIBERO-Plus Evaluation

Prepare the LIBERO-Plus assets, ImageMagick environment, model services, and agent configuration as described in the root [README](../../README.md). Run all commands from the repository root.

## Single-Dimension Smoke Test

```bash
conda activate EmergeHarness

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

Use `--dry-run` to generate the task plan without starting simulation.

Add `--collect` to collect and review VLA clips; see the [collection smoke test](../../README.md#6-run-a-collection-smoke-test).

## Robustness Dimensions

| Argument | Dimension |
|---|---|
| `camera_viewpoints` | Camera Viewpoints |
| `robot_initial_states` | Robot Initial States |
| `language_instructions` | Language Instructions |
| `light_conditions` | Light Conditions |
| `background_textures` | Background Textures |
| `sensor_noise` | Sensor Noise |
| `objects_layout` | Objects Layout |

Repeat `--dimension` to combine dimensions, or use `--dimension all` to select all seven. `--count N` selects N episodes per dimension, so `--dimension all --count 100` runs 700 episodes. LIBERO-Plus requires `--trials-per-task 1`.

Example for all seven dimensions:

```bash
MUJOCO_GL=egl python scripts/LiberoPlus_eval/eval_libero_plus_agent.py \
  --agent-config dev/agent.local.json \
  --driver-config dev/libero_plus_eval.json \
  --profile-path robot/profiles/libero_plus_mujoco.md \
  --dimension all \
  --count 100 \
  --trials-per-task 1 \
  --workers 5 \
  --seed 7 \
  --record-video \
  --output-dir artifacts/libero_plus_agent_eval/all_count100
```

## Resume and Retry

Resume an interrupted evaluation by repeating the original command and output directory with `--resume`. Unfinished episodes and infrastructure errors are scheduled again.

- `--resume --retry-agent-stops`: also rerun unsuccessful episodes whose latest termination reason is `agent_exit_0:stop`.

Keep the dimensions, count, seed, profile, and output directory unchanged. Summaries use the latest result for each episode.

## Plus Geometry Recovery

To enable bounded VGGT retries for perturbed viewpoints, set the following before starting the Plus services:

```bash
export VGGT_VIEW_RECOVERY=1
```

Then rerun the complete service startup command from the root README. This setting only changes view retries after VGGT geometry-quality rejection; it does not replace end-to-end episode evaluation.

## Video and Outputs

- `--record-video`: save `rollout.mp4`.
- `--no-web-video`: skip H.264 conversion.
- `--stream`: view concurrent rollouts at `http://127.0.0.1:8008/`.
- `--continue-on-error`: continue scheduling after an infrastructure error.

The output directory contains:

- `evaluation_plan.json`, `results.jsonl`, and `summary.json`;
- `libero_plus_grid.json` and `libero_plus_grid.md`;
- per-dimension selections and summaries, attempt logs, workspaces, and optional videos.

View the complete option list with:

```bash
python scripts/LiberoPlus_eval/eval_libero_plus_agent.py --help
```
