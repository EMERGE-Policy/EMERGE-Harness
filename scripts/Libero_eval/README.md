# LIBERO Standard Evaluation

Complete the environment, model, agent, and service setup in the root [README](../../README.md), then run evaluation commands from the repository root.

## Single-Task Smoke Test

```bash
conda activate EmergeHarness

MUJOCO_GL=egl python scripts/Libero_eval/eval_libero_agent.py \
  --agent-config dev/agent.local.json \
  --driver-config dev/libero_agent_eval.json \
  --profile-path robot/profiles/libero_7skills_mujoco.md \
  --suite libero_object \
  --task-ids 0 \
  --trials-per-task 1 \
  --workers 1 \
  --seed 7 \
  --record-video \
  --output-dir artifacts/libero_agent_eval/smoke
```

Use `--dry-run` to generate the evaluation plan without starting simulation. Use `--max-steps 16` for a short execution-path check.

Add `--collect` to collect and review VLA clips. See the [collection smoke test](../../README.md#6-run-a-collection-smoke-test) for the output paths and conversion command.

## Task Selection

- `--suite`: `libero_spatial`, `libero_object`, `libero_goal`, `libero_10`, or `all`.
- `--task-ids`: `0`, `0,2,3`, `2-5`, or `all`.
- `--trials-per-task`: number of trials per task.
- `--workers`: number of concurrent environments; choose a value compatible with model-service throughput and API limits.

Run the complete protocol with:

```bash
MUJOCO_GL=egl python scripts/Libero_eval/eval_libero_agent.py \
  --agent-config dev/agent.local.json \
  --driver-config dev/libero_agent_eval.json \
  --profile-path robot/profiles/libero_7skills_mujoco.md \
  --full \
  --workers 4 \
  --seed 7 \
  --record-video \
  --output-dir artifacts/libero_agent_eval/full
```

`--full` runs 50 trials for each of the 40 tasks across all four suites, for 2,000 episodes in total.

## Resume and Retry

Resume an interrupted evaluation by repeating the original command and output directory with:

```text
--resume
```

To rerun episodes recorded as `infrastructure_error`, use:

```text
--resume --retry-infrastructure-errors
```

Keep the profile, task selection, seed, and output directory unchanged. Summaries use the latest result for each episode.

## Video and Outputs

- `--record-video`: save `rollout.mp4`.
- `--no-web-video`: skip H.264 conversion.
- `--stream`: view concurrent rollouts at `http://127.0.0.1:8008/`; forward this port when running remotely.
- `--continue-on-error`: continue scheduling after an infrastructure error.

The output directory contains:

- `evaluation_plan.json`: task plan and configuration summary;
- `results.jsonl`: episode results and resume state;
- `summary.json`: aggregated success rates;
- attempt directories containing `result.json`, logs, the workspace, and optional videos.

View the complete option list with:

```bash
python scripts/Libero_eval/eval_libero_agent.py --help
```
