# LIBERO-Plus 评测

[English](README.md)

先按根目录 [README](../../README.zh-CN.md) 准备 LIBERO-Plus assets、ImageMagick、模型服务和 Agent 配置。所有命令在仓库根目录运行。

## 单维度验证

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

`--dry-run` 仅生成任务计划，不启动仿真。

加上 `--collect` 即可采集和自动评审 VLA 片段，见[单任务采集验证](../../README.zh-CN.md#6-单任务采集验证)。

## 鲁棒性维度

| 参数 | 维度 |
|---|---|
| `camera_viewpoints` | Camera Viewpoints |
| `robot_initial_states` | Robot Initial States |
| `language_instructions` | Language Instructions |
| `light_conditions` | Light Conditions |
| `background_textures` | Background Textures |
| `sensor_noise` | Sensor Noise |
| `objects_layout` | Objects Layout |

重复传入 `--dimension` 可组合多个维度；`--dimension all` 选择全部七个维度。
`--count N` 表示每个维度选择 N 个 episode，因此 `--dimension all --count 100` 共运行 700 个 episode。LIBERO-Plus 要求 `--trials-per-task 1`。

完整七维评测示例：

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

## 恢复与重试

中断后使用原参数和原输出目录追加 `--resume`。未完成项和基础设施错误会继续运行。

- `--resume --retry-agent-stops`：重新运行未成功且以 `agent_exit_0:stop` 结束的 episode。

保持维度、count、seed、profile 和输出目录不变。汇总使用每个 episode 最新一次结果。

## Plus 几何恢复

需要在扰动视角下启用有限 VGGT 重试时，启动 Plus 服务前设置：

```bash
export VGGT_VIEW_RECOVERY=1
```

设置后重新执行根 README 中的完整服务启动命令。该选项仅改变 VGGT 几何质量检查失败后的视图重试，不替代端到端 episode 评测。

## 视频与输出

- `--record-video`：保存 `rollout.mp4`；
- `--no-web-video`：跳过 H.264 转换；
- `--stream`：在 `http://127.0.0.1:8008/` 查看并发视频；
- `--continue-on-error`：基础设施错误后继续调度。

输出目录包含：

- `evaluation_plan.json`、`results.jsonl` 和 `summary.json`；
- `libero_plus_grid.json` 与 `libero_plus_grid.md`；
- 各维度的选择记录、汇总、attempt 日志、workspace 和可选视频。

完整参数见：

```bash
python scripts/LiberoPlus_eval/eval_libero_plus_agent.py --help
```
