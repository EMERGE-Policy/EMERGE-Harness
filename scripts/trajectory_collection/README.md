# Reviewed Trajectory Collection

[简体中文](README.zh-CN.md)

EMERGE-Harness can collect phase-level VLA trajectories during LIBERO and LIBERO-Plus evaluation. Each candidate clip is reviewed by a vision-capable reviewer agent, and only clips from successful task rollouts are exposed to the training pipeline.

Collection is optional. Evaluation behavior remains unchanged when `--collect` is omitted.

## 1. Enable Collection

Run the commands below from the repository root. Configure the agent as described in the root [README](../../README.md). The reviewer uses the same provider and model as the main agent, so the selected model must support image inputs and tool calling.

Add `--collect` to an evaluation command. For example:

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
  --collect \
  --output-dir artifacts/libero_agent_eval/collection_smoke
```

The same flag works with `scripts/LiberoPlus_eval/eval_libero_plus_agent.py`.

Collection-related options are:

| Option | Description |
|---|---|
| `--collect` | Enable phase recording and automatic review. |
| `--collect-root PATH` | Set the dataset root. The default is `<output-dir>/collection`. |
| `--post-success-timeout-s SECONDS` | Maximum time to wait for review after task success. The default is 900 seconds. |

Automatic review adds model API requests and can make a collecting run finish later than an evaluation-only run.

## 2. Clip Selection

A candidate clip represents one local VLA phase. Consecutive `vla_execute` calls with the same skill and instruction are combined into one clip. The clip contains:

- the final approach frames immediately before the first VLA call; and
- all executed frames from the VLA phase.

By default, the approach prefix is one eighth of the executed VLA steps and is capped at 100 frames. Planning, perception, verification, idle time, standalone gripper commands, and unrelated transport motions are not included.

The deterministic segmenter discards a phase before review when it is truncated, interrupted by re-staging, or labelled with an instruction whose first word does not match the routed skill. With the default configuration, phases shorter than 20 VLA steps are also discarded.

The reviewer then uses sampled frames, execution metadata, and the skill completion criterion from the active profile to choose `keep` or `discard`. A clip is kept only when the local skill is visibly complete and the execution is clean and coherent.

A positive review alone is not sufficient for training:

- clips remain under `held/` while the complete task rollout is still running;
- all accepted clips are published only after the simulator reports task success; and
- if the rollout ends without success, its held clips are discarded.

This prevents locally plausible phases from failed long-horizon rollouts from entering the training view.

## 3. Output Layout

The default collection root is `<output-dir>/collection`:

```text
<collection-root>/
├── clips/<suite>/<task>__<skill>__<id8>/
│   ├── demo.hdf5
│   ├── demo_0.json
│   ├── clip.json
│   └── preview.mp4
├── discarded/<clip-id>.json
├── held/<rollout-id>/...
├── .rollouts/<rollout-id>.json
└── train/
    ├── hdf5/<suite>/<name>_demo.hdf5 -> ../../../clips/<suite>/<name>/demo.hdf5
    └── annotations/<suite>/<name>    -> ../../../clips/<suite>/<name>/
```

- `clips/` contains reviewed clips from successful rollouts.
- `discarded/` contains decisions and metadata without trajectory frames.
- `held/` contains accepted clips whose rollout has not yet succeeded; it is not part of the training view.
- `train/` provides converter-compatible symbolic links to published clips.
- `clip.json` stores collection and review metadata and is not used as model supervision.
- `preview.mp4` shows the third-person and wrist views for inspection and is not used for training.

Each HDF5 demo contains the executed actions, end-effector state, gripper state, third-person images, and wrist-camera images. Its annotation JSON assigns one skill and phase-local instruction to the complete clip.

Preserve symbolic links when copying a collection root, for example with `cp -a` or `rsync -a`.

## 4. Validate and Convert Collected Data

First list the suite directories under `$COLLECTION/train/annotations/` and pass those directory names to `--suites`. For example, if only `libero_object/` exists, use `--suites libero_object`:

```bash
COLLECTION=artifacts/libero_agent_eval/collection_smoke/collection

training/vla/.venv/bin/python training/vla/scripts/convert_libero_hdf5.py \
  --hdf5-root "$COLLECTION/train/hdf5" \
  --annotations-dir "$COLLECTION/train/annotations" \
  --suites libero_object \
  --validate-only
```

After validation, convert the data to the local LeRobot representation:

```bash
training/vla/.venv/bin/python training/vla/scripts/convert_libero_hdf5.py \
  --hdf5-root "$COLLECTION/train/hdf5" \
  --annotations-dir "$COLLECTION/train/annotations" \
  --suites libero_object \
  --repo-id libero_collected \
  --output-root datasets/libero_collected
```

The output directory must not already exist. LIBERO-Plus clips are stored under their source Standard suite and use the same conversion command.

## 5. Resume and Interrupted Runs

To resume evaluation scheduling, repeat the original command with the same output directory and add `--resume`. This resumes the evaluation plan only; it does not migrate or review queued clips from an earlier attempt workspace.

During a graceful shutdown, the reviewer closes the current phase and drains its queue within the configured timeout. The episode `result.json` records `collection.unreviewed_clips` and `collection.post_success_wait_timed_out` for inspection.

If the process is forcefully interrupted or review times out, queued clips remain under that attempt's `workspace/.collection/`. A resumed episode creates a new attempt workspace and does not automatically consume the previous queue, so preserve the earlier attempt directory when investigating unfinished reviews. After repeated review failures, a clip is discarded with the failure reason recorded in `discarded/`.

Only data linked under `train/` is ready for conversion. Clips left under `held/` remain excluded unless their rollout was recorded as successful and publication completed.

Useful checks are:

```bash
find "$COLLECTION/clips" -name clip.json | sort
find "$COLLECTION/discarded" -name '*.json' | sort
find "$COLLECTION/held" -name clip.json | sort
```
