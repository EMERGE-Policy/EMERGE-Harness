# Agent 自主采集数据：动作需求

状态：已实现（`robot/collection/`、`Emerge/agent/data_reviewer.py`、`Emerge/subagents/data_review/`），见第 9 节。微调不在本模块范围内。

## 1. 目的

当前执行范式是：`object_location` 定位 → attach（`move_to_pose` / `move_linear` / `follow_arc`）粗接近 → `vla_execute` 调用技能 LoRA 专家完成接触阶段。

本模块让 Agent 在仿真中自主执行任务，同时采集 VLA 执行阶段的轨迹。由评审 subagent 评价每段数据的好坏，只保留好数据，并严格按训练数据格式保存。微调由使用者自行完成，不在本模块范围内。

## 2. 术语

- **VLA 调用**：一次 `execute_robot_action(action_type="vla_execute")`。
- **阶段**：一个技能对一个目标的一次局部操作，例如"抓起杯子"（`pick`）。一个阶段可能包含一次或连续多次 VLA 调用，例如 pick 先跑 60 步，再续跑 20–30 步。
- **attach 运动**：`move_to_pose`、`move_linear`、`follow_arc` 实际执行的动作。`set_gripper` 不算 attach 运动。
- **前缀**：该阶段第一次 VLA 调用之前，attach 运动的最后 N 步。
- **N**：该阶段 VLA 实际执行总步数的 1/8，向上取整。例如 VLA 共执行 60 + 20 = 80 步，则 N = 10。

## 3. 一条样本的组成

一个阶段对应一条样本，由前缀和 VLA 主体首尾相接拼成：

```
[attach 运动的最后 N 步] + [VLA 调用 1] + [VLA 调用 2] + ... + [VLA 调用 k]
 └──────────────────────── 一条连续样本 ────────────────────────┘
```

### 3.1 前缀

- 从第一次 VLA 调用往前回溯，只取 attach 运动实际执行的动作帧，累计取最后 N 步。
- 任意一种 attach 运动（`move_to_pose` / `move_linear` / `follow_arc`）都可以作为前缀来源。
- N 按该阶段全部 VLA 调用实际执行的步数计算，不按 `step` 预算计算。
- 如果最后一个 attach 运动不足 N 步，继续向更早的 attach 运动回溯补足；更早已经没有 attach 运动时，有多少取多少。
- `set_gripper` 的帧不计入前缀，也不进入样本。
- VLA 之前没有 attach 运动时（例如 Direct Pick），样本只包含 VLA 主体。

### 3.2 VLA 主体

- 包含该阶段全部 VLA 调用实际执行的动作帧。

### 3.3 拼接

- Agent 思考、定位（`object_location`）、验证（`task_verification`）、读取状态等期间没有动作执行，这些时段全部过滤掉。前缀与 VLA 之间、同一阶段的多次 VLA 调用之间，都按实际执行的动作帧直接接起来。
- 去掉 `set_gripper` 之后，拼接处的夹爪状态可能出现一两帧跳变。当前接受这一点，后续视训练效果再决定是否调整。

### 3.4 不采集的内容

- attach 运动中前缀之外的部分（远距离粗接近、transport 等）。
- 不属于任何 VLA 阶段的单独 attach 运动或 `set_gripper`。

## 4. 标签

整条样本（包括前缀）使用该阶段的标签：

- `skill`：该阶段 `vla_execute` 的 `skill`（bank skill）。
- `local_instruction`：该阶段的局部指令，与 `vla_execute` 的 `instruction` 一致。

## 5. 好坏评价

- 由评审 subagent 在线评价，不需要人工参与。
- 评判标准不写成固定阈值。评审从片段中抽几帧，结合 VLA 调用次数、每次调用的步数，以及该技能在 profile `vla-skills` 中的 `completion` 描述，定性判断：
  - 少量调用就利落完成的，是好数据，保留；
  - 连续多次调用才完成、失败后重来、动作质量差（例如碰倒其他物体）的，丢弃。
- 一个任务有多个子任务、会多次调用 VLA，每个阶段单独评价、单独决定是否保留。
- **整个任务失败，则该次 rollout 的所有片段都不要**：评审保留的片段先暂存在 `held/<rollout_id>/`，不进入训练视图；环境判定任务成功（`check_success()`）时整体转入 `clips/`，之后评审保留的片段直接写入 `clips/`；rollout 在任务成功前结束（超时、Ctrl+C、reset、driver 关闭），暂存片段删除，记录写入 `discarded/`（`dropped_by: task_failed`）。进程被强制杀掉、来不及清理时，片段留在 `held/` 中，同样不在训练视图里。一次 rollout 指一次环境加载，直到 reset、切换场景或关闭。
- 阶段没有完成（Agent 放弃或改走其他路线），该阶段的数据不保留。

## 6. 采集方式

采集是常驻模块，不依附于评测脚本。平常运行（CLI / TUI / Web 加 `robot.controller`）和评测运行，都以同样的方式采集、评审、入库。模块分为两侧，主 Agent 不参与，也不知道采集的存在：

```
driver 进程                                Agent 进程
采集器 → 切分器 → 片段写入待评审队列  ──▶  评审器（常驻，与 Agent 循环同起同停）
                                            └─ 对每个片段调用评审 subagent data_review
                                                └─ 保留的片段写入数据集
主 Agent：照常执行任务，不做任何与采集相关的事
```

### 6.1 开关

- driver 侧：driver 配置中的 `collection` 区块（`enabled`、输出目录 `root` 等），随 driver 加载。
- Agent 侧：Agent 配置中新增 `DataReviewConfig`（与 `VisualMonitorConfig` 并列，含 `enabled`、并发数、单次评审超时等）。
- 评测脚本的 `--collect` 只是替两侧写入这些配置。关闭时不影响现有行为。

### 6.2 采集器（driver 侧）

- 挂在 `robot/mujoco_simulation/mujoco_actions.py` 的动作分发处和环境的 `step()` 上。
- 持续写出每一帧实际执行的动作：执行前的观测（agentview 与 wrist 图像、末端位姿、夹爪 qpos 等状态），这一步的 7 维动作，以及该帧所属动作（类型、`skill`、`instruction`）。
- 每个动作开始、结束时发出事件。
- 不做任何判断，不关心阶段。Agent 思考期间没有 `step()`，自然不产生帧。

### 6.3 切分器（driver 侧）

- 代码实现，确定性，不使用 LLM。与采集器在同一进程，作为独立模块，消费采集器的动作事件和帧。
- 以每次 VLA 调用的 `skill + instruction` 作为阶段的键，不看 PLAN。规则：
  1. 一个 `vla_execute` 开始时，如果它的键与当前阶段不同（或当前没有阶段），先关闭当前阶段并上传，再开启新阶段。
     - 切分器缓冲上一个阶段结束以来的全部 attach 运动帧。N 取决于该阶段 VLA 的总步数，要到阶段关闭时才知道，所以前缀在阶段关闭时按 N 从缓冲中截取。
  2. 键相同，则续接到当前阶段，调用次数加 1。
  3. 键相同、但两次调用之间有 attach 运动（重新 staging）：前一次尝试视为失败，当前阶段丢弃；重新 staging 之后的这次调用开启新阶段，staging 运动作为它的前缀。`set_gripper` 帧照旧去掉。
  4. 出现以下任一情况时，关闭当前阶段：
     - 环境报告任务成功（上传）；环境 `done`，例如步数上限（丢弃）；
     - 收到 `close_phase` 请求（一轮对话结束时由评审器发出，见 6.4）：本轮正常完成则上传；本轮超时、被取消或 Ctrl+C（请求带 `discard`）则丢弃；
     - 场景 reset / switch_scene，或 driver 关闭（丢弃）；
     - 改用其他策略后端执行动作，例如 `wam_execute`（丢弃）。
- 一个 PLAN 小阶段可能对应多次 VLA 调用：
  - 同一技能多次调用（例如 pick 60 步再续跑 20 步）是同一个阶段，合成一条样本，元信息记录调用次数和每次步数；
  - 包含多个技能（例如 pick 再 place）则切成多条样本，各自使用自己的 `skill` 标签，分别评审。
- 以下阶段在切分时直接丢弃，不送评审，只在日志中记录：
  - 被截断的阶段（第 4 条中标为丢弃的情况）；
  - 重新 staging 之前的那次失败尝试（第 3 条）；
  - VLA 实际步数少于 `min_vla_steps`（默认 20，即 1 秒）的阶段；
  - 指令第一个词与 `skill` 不一致的阶段（见 7.3）。
- VLA 是否在语义上完成（例如 pick 没抓到），切分器无法确定性判断，仍交给评审。
- 片段元信息：片段 id、`skill`、`instruction`、`source_task`、VLA 调用次数、每次调用的步数、总帧数、前缀帧数、关闭原因。
- 片段写入待评审队列（落盘目录），写入后立即返回，不等待评审。

### 6.4 评审器（Agent 侧）

- 新增常驻组件，与 `Emerge/agent/visual_monitor.py` 的 `VisualMonitor` 并列，不合并进去：
  - VisualMonitor 负责在 VLA 执行中及时打断，要求低延迟、串行判断；评审耗时长，共用会延后打断，改变机器人行为和采集到的数据。
  - 两者开关独立，输入输出也不同。
- 照搬 VisualMonitor 的写法：
  - 在 `Emerge/agent/loop.py` 中，与 `_start_visual_monitor` / `_stop_visual_monitor` 并列，增加 `_start_data_reviewer` / `_stop_data_reviewer`，跟随 Agent 循环启停；
  - 独立线程加自带的 asyncio 循环，提供 `start()` / `stop()` / `is_running`；
  - 用 `SubagentContextBuilder` 与同一个 provider / model 调用评审 subagent。
- 职责：
  - 监视待评审队列，有新片段就调用 `data_review`，按配置的并发数处理；
  - 订阅 Agent 循环已有的 `assistant.message(final=true)` 事件。一轮对话结束时，通过 controller 请求通道（`.controller/requests`，新增操作 `close_phase`）请求切分器关闭当前阶段。controller 串行处理，`close_phase` 排在正在执行的动作之后，不会切断 VLA。本轮对话立即结束，评审在后台继续；
  - 启动时先处理队列中遗留的片段（例如上次在 Agent 不运行时上传，或未评审完的）；
  - 停止时先把队列处理完再退出（受单次评审超时约束）。

### 6.5 评审 subagent

- 新增 `data_review`，结构参照 `Emerge/subagents/task_verification`，由评审器调用，不注册给主 Agent。
- 只负责评审：输入一个片段，读取元信息并抽帧，按第 5 节定性判断，输出"保留/丢弃 + 简短理由"。
- 保留的片段按第 7 节格式写入数据集（单一写入者），丢弃的片段删除帧，结论写入 `discarded/<clip_id>.json`。

### 6.6 评测脚本

- `scripts/Libero_eval/eval_libero_agent.py` 读到 `success` 时，只记下成功，不立即结束 Agent，而是等待 Agent 进程自己退出（评审器在进程退出前会处理完队列）。
- 环境因步数上限等原因 `done` 时，按同样的方式处理。
- 等待设上限（例如 `--post-success-timeout-s`）。超时后按现有方式强制结束，未评审的片段留在队列中，下次评审器启动时处理，并在结果中标记。

## 7. 输出数据格式

严格按训练数据转换脚本 `training/vla/scripts/convert_libero_hdf5.py` 的输入要求保存，保存后可直接用该脚本转换。

### 7.1 目录结构

每个保留片段一个文件夹，数据、标注、元信息和预览放在一起：

```
<collection_root>/
├── clips/<suite>/<task>__<skill>__<id8>/
│   ├── demo.hdf5          # data/demo_0
│   ├── demo_0.json        # 标注
│   ├── clip.json          # 片段元信息与评审结论，不参与训练
│   └── preview.mp4        # 预览：左第三人称、右手腕相机，已转正，标注前缀/VLA 帧；不参与训练
├── discarded/<clip_id>.json                       # 被丢弃片段的元信息与评审结论，不保存帧
├── held/<rollout_id>/<task>__<skill>__<id8>/       # 任务尚未成功的 rollout 的保留片段，不参与训练
├── .rollouts/<rollout_id>.json                    # rollout 结果：running / success / failed
└── train/                                         # 只有相对路径符号链接，按转换脚本要求排列
    ├── hdf5/<suite>/<task>__<skill>__<id8>_demo.hdf5 -> clips/.../demo.hdf5
    └── annotations/<suite>/<task>__<skill>__<id8>   -> clips/.../
```

- `<suite>`、`<task>` 取当前场景对应的 LIBERO 任务；`<id8>` 是片段 id 的前 8 位。同一次 rollout 的 pick 与 place 片段是两个文件夹、两个 HDF5。
- 转换时使用 `--hdf5-root <collection_root>/train/hdf5 --annotations-dir <collection_root>/train/annotations`。
- 复制或移动采集目录时需保留符号链接（`cp -a`、`rsync -a`）。
- 转换脚本的 `--suites` 只接受 `libero_spatial`、`libero_object`、`libero_goal`、`libero_10`。LIBERO-Plus 的任务由这四个 suite 扩展而来，同样按所属 suite 存放，`<task>` 用扰动任务自身的名字。
- 写入由单一写入者完成（文件锁），片段文件夹先在临时目录写完再整体改名，不会出现写了一半的文件夹。

### 7.2 HDF5 字段

每个 `data/demo_<i>` 包含 n 帧，第 t 帧为执行 `actions[t]` 之前的观测：

| 字段 | 形状 / 类型 | 来源 |
|---|---|---|
| `actions` | (n, 7) float32 | 实际送入环境的 7 维动作（`step()` 中裁剪到 [-1, 1] 之后） |
| `obs/ee_pos` | (n, 3) float32 | `robot0_eef_pos` |
| `obs/ee_ori` | (n, 3) float32 | `robot0_eef_quat` 转 axis-angle，与 executor 的 `_quat2axisangle` 一致 |
| `obs/gripper_states` | (n, 2) float32 | `robot0_gripper_qpos` |
| `obs/agentview_rgb` | (n, 128, 128, 3) uint8 | agentview 原始观测 |
| `obs/eye_in_hand_rgb` | (n, 128, 128, 3) uint8 | 手眼相机原始观测 |

- 图像保存原始观测的朝向，不做 180° 旋转，转换脚本会自行旋转（与 executor 的 `_prepare_image` 对应）。
- 当前评测配置 `dev/libero_agent_eval.json` 中 agentview 与手眼相机渲染为 256×256，保存时缩放到 128×128。
- 所有数值必须有限（无 NaN / Inf）。

### 7.3 标注 JSON

每个 demo 一个文件，一个 segment 覆盖整条样本（包括前缀）：

```json
{
  "annotation_status": "approved",
  "frame_index_base": 0,
  "interval_convention": "closed",
  "fps": 20,
  "total_frames": 88,
  "source_task": "put the black bowl on the plate",
  "segments": [
    {"start_frame": 0, "end_frame": 87, "skill": "pick", "task": "pick up the black bowl"}
  ],
  "unlabelled_intervals": []
}
```

- `annotation_status` 为 `approved`，表示已通过评审。
- 每一帧必须恰好被覆盖一次。
- `skill` 为小写标识符；`task` 的第一个词必须等于 `skill`，否则转换脚本会拒绝。不满足这一条的片段直接丢弃，不送评审、不保存，只在日志中记录。例如 `skill: pick` 但指令为 `grasp the ...`，或借用 pick 专家的 push 阶段（指令为 `push ...`）。

### 7.4 片段元信息

`clip.json`（丢弃的片段为 `discarded/<clip_id>.json`）记录片段 id、对应的 demo 路径、`skill`、`instruction`、`source_task`、VLA 调用次数、每次调用的步数、总帧数、前缀帧数、关闭原因，以及评审结论与理由。该文件不参与训练。

## 8. 待核对

- `obs/ee_ori` 的计算方式需与官方 LIBERO HDF5 对比确认一致。
- 256→128 缩放的插值方式需与训练数据的观感一致；如有差异，可改为直接以 128×128 渲染一路录制用图像。

## 9. 实现对照

| 文档角色 | 代码 |
|---|---|
| 采集器 | `robot/collection/recorder.py`（`PhaseRecorder`），由 `robot/drivers/mujoco_driver.py` 在 `collection.enabled` 时挂到环境的 `step_listener` 上 |
| 切分器 | `robot/collection/segmenter.py`（`PhaseSegmenter`），规则与第 3、6.3 节一致 |
| 待评审队列 | `robot/collection/queue.py`，位于 `<workspace>/.collection/{pending,reviewing}/<clip_id>/`（`clip.json` + `clip.npz`）。driver 开启采集时写 `.collection/collection.json`，评审器只在它存在时工作 |
| 训练格式写入 | `robot/collection/dataset.py`，单一写入者（文件锁），`demo_<i>` 连续编号 |
| `close_phase` | `Emerge/runtime/controller_control.py::new_close_phase_request`，`robot/controller.py` 中无需清理握手、直接处理 |
| 评审器 | `Emerge/agent/data_reviewer.py`，在 `AgentLoop` 中随 Agent 启动；`aclose()` 时先请求 `close_phase`，再把队列评审完 |
| 评审 subagent | `Emerge/subagents/data_review/`，提交工具 `submit_data_review(decision, reason)` |
| 配置 | driver：`collection.{enabled, root, prefix_ratio=0.125, max_prefix_frames=100, min_vla_steps=20}`；Agent：`dataReview.{enabled, maxConcurrency, sampleFrames, reviewTimeoutSeconds, maxReviewAttempts, closePhaseTimeoutSeconds, drainTimeoutSeconds}` |
| 评测脚本 | `--collect`、`--collect-root`（默认 `<output-dir>/collection`）、`--post-success-timeout-s` |

补充说明：
- 一轮对话结束时由 `aclose()` 统一关闭阶段并清空队列；最终回复不等待评审，但 Agent 进程退出前会等评审完成（上限 `drainTimeoutSeconds`）。
- 评审连续失败 `maxReviewAttempts` 次的片段按丢弃处理，并留下记录。
- 评审与存储失败共用 `maxReviewAttempts` 重试上限。达到上限后写入丢弃记录；若连丢弃记录也无法保存，则将队列片段移入 `.collection/failed/`，保留诊断材料且不再自动调用模型。无效元信息也进入此隔离目录。
- driver 在 `.collection/collection.json` 中登记每次 rollout 的输出根目录，评审器只使用这一绑定，并校验片段标识、标签及解析后的路径边界。`write_file` / `edit_file` 禁止修改 `.collection/` 及其子路径。该保护针对 Agent 文件工具；可执行任意本机代码的进程仍由操作系统权限约束。
- 成功任务的片段发布先写入 `.publishing/<clip_id>.json`，再迁移数据、更新元信息、依次建立 HDF5 和标注链接。driver 或评审器重启时会重放未完成的发布，也会处理成功状态下尚未迁出的 `held/` 片段；发布失败后 recorder 的结束流程仍可重试。
- 评审时给模型的图像会转正（原始渲染上下颠倒），写入数据集的仍为原始朝向。
- 依赖：主环境新增 `h5py`（已加入 `libero` 可选依赖）。
