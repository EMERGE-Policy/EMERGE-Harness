# 轨迹采集与自动评审

[English](README.md)

EMERGE-Harness 可以在 LIBERO 和 LIBERO-Plus 评测过程中采集阶段级 VLA 轨迹。每个候选片段会由支持视觉输入的评审 Agent 自动检查，且只有来自成功完整任务运行（rollout）的片段才会进入训练数据视图。

轨迹采集是可选功能。不使用 `--collect` 时，评测行为保持不变。

## 1. 启用采集

以下命令均在仓库根目录执行。首先按照根目录[中文 README](../../README.zh-CN.md) 配置 Agent。评审 Agent 与主 Agent 使用相同的 provider 和模型，因此所选模型必须支持图像输入和工具调用。

在评测命令中加入 `--collect`。例如：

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

`scripts/LiberoPlus_eval/eval_libero_plus_agent.py` 同样支持该参数。

采集相关参数如下：

| 参数 | 说明 |
|---|---|
| `--collect` | 开启阶段记录和自动评审。 |
| `--collect-root PATH` | 指定数据集根目录，默认为 `<output-dir>/collection`。 |
| `--post-success-timeout-s SECONDS` | 任务成功后等待评审完成的最长时间，默认为 900 秒。 |

自动评审会增加模型 API 请求，因此采集任务可能比纯评测任务更晚结束。

## 2. 片段筛选规则

每个候选片段对应一个局部 VLA 阶段。连续调用且技能和指令相同的 `vla_execute` 会合并成一个片段。片段包含：

- 第一次 VLA 调用前最后一段接近动作；
- 当前 VLA 阶段实际执行的全部帧。

默认配置下，接近动作前缀长度为 VLA 实际执行步数的八分之一，最多保留 100 帧。规划、感知、验证、等待、单独的夹爪指令以及无关的远距离搬运动作不会进入片段。

确定性切分器会在评审前直接丢弃执行被截断、被重新 staging 打断，或者局部指令第一个词与路由技能不一致的阶段。在默认配置下，VLA 执行不足 20 步的阶段也会被丢弃。

随后，评审 Agent 根据抽样帧、执行元数据以及当前 profile 中的技能完成条件，给出 `keep` 或 `discard`。只有局部技能已经明确完成，且动作连续、干净、没有明显失败或重试时，片段才会保留。

通过阶段评审并不代表数据立即进入训练集：

- 完整任务仍在运行时，接受的片段暂存在 `held/`；
- 只有仿真确认整个任务成功后，所有接受的片段才会正式发布；
- rollout 未成功结束时，其暂存片段会被丢弃。

这样可以避免失败的长程任务中局部看似合理的动作进入训练数据。

## 3. 输出目录

默认采集目录为 `<output-dir>/collection`：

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

- `clips/` 保存通过评审且完整任务成功的片段。
- `discarded/` 只保存丢弃决定和元数据，不保存轨迹帧。
- `held/` 保存尚未确认完整任务成功的候选片段，不属于训练视图。
- `train/` 通过符号链接提供转换脚本可直接读取的目录结构。
- `clip.json` 保存采集和评审元数据，不作为模型监督信号。
- `preview.mp4` 用于查看第三人称和手腕相机画面，不参与训练。

每个 HDF5 demo 包含实际执行的动作、末端状态、夹爪状态、第三人称图像和手腕相机图像。对应的标注 JSON 使用一个技能和一条阶段局部指令覆盖整个片段。

复制采集目录时需要保留符号链接，例如使用 `cp -a` 或 `rsync -a`。

## 4. 验证与转换采集数据

先查看 `$COLLECTION/train/annotations/` 下有哪些 suite 子目录，并将这些目录名传给 `--suites`。例如，仅存在 `libero_object/` 时，使用 `--suites libero_object`：

```bash
COLLECTION=artifacts/libero_agent_eval/collection_smoke/collection

training/vla/.venv/bin/python training/vla/scripts/convert_libero_hdf5.py \
  --hdf5-root "$COLLECTION/train/hdf5" \
  --annotations-dir "$COLLECTION/train/annotations" \
  --suites libero_object \
  --validate-only
```

验证通过后，将数据转换为本地 LeRobot 表示：

```bash
training/vla/.venv/bin/python training/vla/scripts/convert_libero_hdf5.py \
  --hdf5-root "$COLLECTION/train/hdf5" \
  --annotations-dir "$COLLECTION/train/annotations" \
  --suites libero_object \
  --repo-id libero_collected \
  --output-root datasets/libero_collected
```

输出目录不能预先存在。LIBERO-Plus 片段会按照其来源 Standard suite 保存，因此使用相同的转换命令。

## 5. 断点续跑与中断处理

如需继续评测调度，使用原始参数和相同输出目录重新运行，并加入 `--resume`。该参数只恢复评测计划，不会迁移或处理之前 attempt workspace 中尚未评审的片段。

正常退出时，评审器会关闭当前阶段，并在配置的超时时间内处理队列。每个 episode 的 `result.json` 会记录 `collection.unreviewed_clips` 和 `collection.post_success_wait_timed_out`，用于检查是否仍有未完成的评审。

如果进程被强制中断或评审超时，待处理片段会保留在该 attempt 的 `workspace/.collection/` 下。续跑 episode 会创建新的 attempt workspace，不会自动读取之前的队列，因此排查未完成评审时需要保留原 attempt 目录。片段连续评审失败达到上限后会被丢弃，并在 `discarded/` 中记录原因。

只有已经链接到 `train/` 下的数据才可以直接转换。留在 `held/` 中的片段不会进入训练视图，除非对应 rollout 已记录为成功且发布流程已经完成。

可以使用以下命令检查采集结果：

```bash
find "$COLLECTION/clips" -name clip.json | sort
find "$COLLECTION/discarded" -name '*.json' | sort
find "$COLLECTION/held" -name clip.json | sort
```
