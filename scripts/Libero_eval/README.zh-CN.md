# LIBERO Standard 评测

[English](README.md)

完成根目录 [README](../../README.zh-CN.md) 中的环境、模型、Agent 和服务配置后，在仓库根目录运行评测。

## 单任务验证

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

`--dry-run` 仅生成任务计划；`--max-steps 16` 可用于短链路检查。

加上 `--collect` 即可采集和自动评审 VLA 片段，输出目录和转换命令见[单任务采集验证](../../README.zh-CN.md#6-单任务采集验证)。

## 任务范围

- `--suite`：`libero_spatial`、`libero_object`、`libero_goal`、`libero_10` 或 `all`。
- `--task-ids`：支持 `0`、`0,2,3`、`2-5` 或 `all`。
- `--trials-per-task`：每个任务的重复次数。
- `--workers`：并发环境数，需与模型服务吞吐和 API 限额匹配。

完整协议可使用：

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

`--full` 对四个 suite 的 40 个任务分别运行 50 次，共 2000 个 episode。

## 恢复与重试

中断后使用原参数和原输出目录追加：

```text
--resume
```

重新运行记录为 `infrastructure_error` 的 episode：

```text
--resume --retry-infrastructure-errors
```

保持 profile、任务范围、seed 和输出目录不变。汇总使用每个 episode 最新一次结果。

## 视频与输出

- `--record-video`：保存 `rollout.mp4`。
- `--no-web-video`：跳过 H.264 转换。
- `--stream`：在 `http://127.0.0.1:8008/` 查看并发视频；远程运行时转发该端口。
- `--continue-on-error`：基础设施错误后继续调度剩余任务。

输出目录包含：

- `evaluation_plan.json`：任务计划与配置摘要；
- `results.jsonl`：episode 结果和恢复依据；
- `summary.json`：聚合成功率；
- attempt 目录：`result.json`、日志、workspace 和可选视频。

完整参数见：

```bash
python scripts/Libero_eval/eval_libero_agent.py --help
```
