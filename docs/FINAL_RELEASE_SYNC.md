# EMERGE-Harness 最终代码同步与发布说明

本文用于把实验仓库中已经验证的 LIBERO / LIBERO-Plus 实现，整理并同步到公开仓库 `EMERGE-Harness`。它记录当前已完成的清理、仍需合入的文件、禁止进入 Git 的内容，以及最终验证和上传顺序。

## 1. 仓库与同步原则

当前两个工作目录的角色如下：

| 角色 | 路径 |
|---|---|
| 实验结果与最终规则来源 | `<EXPERIMENT_REPO>`，维护者本地的私有实验工作区 |
| 对外发布工作区 | 当前 `EMERGE-Harness` checkout，即 `<RELEASE_REPO>` |

发布工作必须在 `EMERGE-Harness` 的 `release/emerge-harness` 分支完成。实验仓库只作为已验证实现的来源，不应整体复制，更不能把其中的 checkpoint、数据集、日志和评测产物提交到代码仓库。

同步时遵循三条原则：

1. profile、skills、执行器和评测脚本必须作为同一套行为契约审查，不能只复制 profile；
2. 同一路径两侧都已发生修改时进行逐行合并，不能用实验文件直接覆盖发布分支；
3. 模型、数据和代码分别发布。大模型文件进入模型仓库，数据进入数据仓库，GitHub 代码仓库只保留代码、配置、profile、文档和小型测试资产。

## 2. 当前已经完成的发布清理

发布工作区目前已经完成以下修改，后续同步时需要保留：

- 项目名称和克隆示例已从旧仓库名更新为 `EMERGE-Harness`；
- README 和训练文档已改为七专家：`close`、`insert`、`open`、`pick`、`place`、`push`、`turn`；
- 移除了训练代码中的个人绝对路径默认值；
- bank builder 默认不再把本机 checkpoint 路径写入公开 manifest，并提供显式的 `--include-source-paths` 调试选项；
- `.gitignore` 已补充上传缓存、临时文件和 core dump；
- 已通过 Python 3.11 语法检查和 `git diff --check`。

这些修改当前还没有提交或推送；在最终合并前不要丢弃。

## 3. 必须同步的文件

### 3.1 Standard LIBERO 最终 profile

实验结果实际使用的最终 Standard profile 是：

```text
robot/profiles/libero_latest.md
SHA-256: 996fffc48f7fc741ed424f45017d35a753a437530dff50bc95ab20a9fe922f4a
```

该路径和哈希已经由以下正式评测记录确认：

```text
artifacts/libero_agent_eval/1116/all4_5trials_workers5_seed7_latest_v1/evaluation_plan.json
```

发布仓库已经以稳定名称合入该文件：

```text
robot/profiles/libero_7skills_mujoco.md
```

README 和正式评测命令统一引用该稳定名称。发布文件保持与正式评测 profile 完全相同，SHA-256 仍为上文记录值。

### 3.2 与最终 profile 配套的 Agent skill 规则

以下三个文件在实验仓库和发布工作区中存在实质差异，且最终 profile 依赖其中的恢复、staging、Pick/Place 切换和验证规则：

```text
Emerge/skills/planning/SKILL.md
Emerge/skills/vla/SKILL.md
Emerge/skills/attach/SKILL.md
```

需要把实验版本中已经验证的规则逐段合入发布分支，同时保留发布分支已有的 agent-data-collection 相关能力。重点检查：

- verification-driven replanning；
- Pick closed-empty miss 的受限恢复；
- bowl / wine-bottle 的目标前 staging；
- Place 无进展后的单次 relocation；
- parent-geometry proxy；
- attach 的分段几何路径、步数与安全约束；
- 普通状态读取、PLAN 更新和动作后验证不得重复调用主 Agent 的 `observe_scene`。

不要仅凭文件更新时间决定覆盖方向。最终以 Standard 和 Plus profile 的实际调用约束、现有工具接口和 smoke test 为准。

### 3.3 Standard / Plus 评测与 OpenPI 执行链

以下文件需要逐行合并：

```text
scripts/Libero_eval/eval_libero_agent.py
scripts/LiberoPlus_eval/eval_libero_plus_agent.py
external_model_server/openpi_adapter.py
external_model_server/openpi_policy.py
robot/vla/mujoco_policy_executor.py
robot/vla/openpi_bridge.py
```

实验版本中包含服务预检、`service_checks.json`、恢复提示、skill routing 和执行反馈方面的修改；发布分支又包含较新的 Agent 数据采集改动，因此不能直接复制整文件。合并时至少验证：

- `--resume` 不重复执行已经完成的 episode；
- API/Agent/infrastructure error 与真实任务失败分开记录；
- `--retry-agent-stops` 的语义明确且不会覆盖原始结果；
- profile path 和 profile SHA 写入 `evaluation_plan.json` / `results.jsonl`；
- OpenPI health metadata 能报告实际 checkpoint、routing mode 和七个 adapter；
- dense checkpoint 模式允许 profile 中所有已声明 skill 调用同一个 dense policy；
- LoRA bank 模式严格按 `expert_manifest.json` 路由；
- Standard 与 Plus 的默认 episode budget、timeout、worker 和结果目录互不混用。

实验仓库还包含：

```text
scripts/Libero_eval/eval_libero_skill_expert.py
```

如果公开版本要支持固定边界、单专家或 staging 回归测试，则一并同步并补 README；如果只承诺完整 Agent 评测，可以暂不公开，但需要在发布说明中明确范围。

### 3.4 模型服务启动脚本

以下文件存在差异：

```text
scripts/model_server/start_external_model_servers.sh
```

实验版本增加了 Robometer 和 T5 device 相关参数。只有在对应 Python 服务端参数也已合入且完成启动测试时才能同步这些参数；否则保留发布分支当前实现，避免暴露无法工作的 CLI。OpenPI、VGGT、SAM3 三个正式 LIBERO 服务必须优先验证。

### 3.5 训练与模型发布文档

下列文档需要迁入发布仓库并按 `EMERGE-Harness`、七专家和稳定 profile 名称更新：

```text
LIBERO_MODEL_RELEASE.md
LIBERO_RELEASE_CHECKLIST.md
training/README.md
```

迁移时还要修正已知旧描述：

- `training/README.md` 中 “combine the five experts” 应改为 seven experts；
- 不要向代码仓库重新加入与特定发布模型不一致的默认 `norm_stats.json`；
- 不要保留已经不存在的 `.ms_upload_cache` 状态描述；
- Stage 1、Stage 2、最终 bank 的 repo ID、revision、数据 revision 和 SHA 在确定前标成发布阻塞项，不能虚构；
- README 中所有评测命令统一引用最终 Standard / Plus profile。

### 3.6 许可证与测试文件

发布仓库根目录使用 `LICENSE` 声明项目许可证。`training/vla/LICENSE` 仅覆盖训练子目录中的相应代码；第三方子模块、模型权重和数据仍分别服从其上游条款。

当前发布工作区还缺少覆盖最终链路的自动化测试。建议新增小型测试文件，至少覆盖：

- portable `expert_manifest.json` 的必需字段和七技能路由；
- profile 中 `bank_skill` 与 manifest 的一致性；
- dense 模式下七个 profile skill 均可调用共享 policy；
- Standard / Plus evaluator 的 `--dry-run`、结果分类与 `--resume`；
- 公开 bank builder 默认不会写入本机来源路径。

测试只使用合成 manifest、mock service 和小型配置，不提交模型权重或完整评测产物。

## 4. 已经一致、无需重复同步的内容

当前 Plus 最终 profile 已经在发布仓库中：

```text
实验仓库: robot/profiles/libero_plus_latest.md
发布仓库: robot/profiles/libero_plus_mujoco.md
SHA-256: 2c8b2b9a461eebfcfe1181ace8bbfa9e1b61d1eb4c2bcb3af11539b1cd4ebf84
```

两份内容完全一致，因此不需要再次复制。公开文档统一使用稳定名称 `robot/profiles/libero_plus_mujoco.md`。

Git 子模块已经固定到具体 commit，但最终提交前仍需记录一次：

```bash
git submodule status
```

## 5. 模型文件不进入 GitHub 代码仓库

最终七专家 bank 应单独发布到模型平台。GitHub 代码仓库只记录下载地址、不可变 revision 和校验信息。

发布模型副本必须包含：

```text
expert_manifest.json
params/
assets/libero_40tasks_new/norm_stats.json
README.md
许可证和上游归属说明
```

当前实验 bank 的 manifest 含本机来源路径。制作公开副本时必须删除或替换以下 provenance 字段中的绝对路径：

```text
base_checkpoint
dense_source
expert_checkpoints
parent_bank
replacement_history.*_checkpoint
```

运行时必须保留并验证：

```text
schema_version
config_name
bank_size
asset_id
adapter_axis
skill_to_adapter
```

不要直接修改已经用于实验的原 bank；应复制到新的发布目录后清理。最终 norm stats 随模型 bank 或对应数据 revision 发布，不能用其他数据版本的统计替换。

## 6. 禁止同步或提交的内容

以下内容不能进入 `EMERGE-Harness` Git 历史：

```text
artifacts/
checkpoints/
datasets/
logs/
wandb/
.venv/
.cache/
.ms_upload_cache/
*.mp4
*.hdf5
*.parquet
*.ckpt
*.safetensors
~/.Emerge/config.json
任何 API token、代理配置、用户名、内网 IP 或个人绝对路径
```

`summary.json`、`results.jsonl` 和论文图片若需要公开，应放到单独、经过清理的小型 results release 中，或只发布汇总表和生成说明；不要把当前完整 `artifacts/` 目录直接提交。

## 7. 推荐的合并顺序

### 第一步：确认工作区和保留现有修改

```bash
cd /path/to/EMERGE-Harness
git branch --show-current
git status --short
```

预期分支为 `release/emerge-harness`。不要在实验仓库中执行发布提交。

### 第二步：先合入 profile 和 skills

对每个待同步文件先查看差异：

```bash
SRC=/path/to/private-experiment-checkout
RELEASE=/path/to/EMERGE-Harness

git diff --no-index -- "$RELEASE/Emerge/skills/planning/SKILL.md" "$SRC/Emerge/skills/planning/SKILL.md" || true
git diff --no-index -- "$RELEASE/Emerge/skills/vla/SKILL.md" "$SRC/Emerge/skills/vla/SKILL.md" || true
git diff --no-index -- "$RELEASE/Emerge/skills/attach/SKILL.md" "$SRC/Emerge/skills/attach/SKILL.md" || true
```

完成逐段合并后，再加入最终 Standard profile，并更新 README 中的默认 profile 路径。

### 第三步：合并评测与执行链

逐个文件合并第 3.3 节列出的六个文件，每完成一组就运行对应测试。不要等所有文件一次性覆盖后再排错。

### 第四步：补齐发布文档和模型下载信息

迁入第 3.5 节文档；确认公开模型和数据仓库后，再填写准确的 repo ID、revision、校验和及许可证。

### 第五步：静态检查

```bash
cd /path/to/EMERGE-Harness

git diff --check

training/vla/.venv/bin/python -m py_compile \
  scripts/Libero_eval/eval_libero_agent.py \
  scripts/LiberoPlus_eval/eval_libero_plus_agent.py \
  external_model_server/openpi_adapter.py \
  external_model_server/openpi_policy.py \
  robot/vla/mujoco_policy_executor.py \
  robot/vla/openpi_bridge.py \
  training/vla/scripts/build_pi05_skill_lora_bank.py
```

### 第六步：运行最小功能测试

至少完成以下验证：

1. bank manifest / routing 单元测试；
2. OpenPI policy-only 服务启动和 `/healthz` 检查；
3. 七个 skill 的 synthetic routing smoke test；
4. Standard LIBERO `--dry-run` 和 1 个 episode；
5. LIBERO-Plus `--dry-run` 和 1 个 episode；
6. `--resume` 能跳过已完成 episode；
7. API error、agent stop、timeout 和任务失败能被区分；
8. 从全新目录下载模型后的冷启动，不依赖原训练目录、软链接或缓存。

### 第七步：按逻辑拆分提交

建议至少拆成三次提交：

```text
1. release: sanitize public training and repository configuration
2. libero: merge final profiles, skills, runtime, and evaluators
3. docs: add model release, reproduction, and final sync documentation
```

提交前检查：

```bash
git status --short
git diff --stat
git diff --check
```

### 第八步：新 clone 验证后再推送

在临时空目录 clone 待发布分支，初始化子模块，按 README 从零执行安装、模型下载、服务启动和最小评测。只有冷启动通过后，才推送到 `EMERGE-Harness` 远程并创建 Pull Request。

## 8. 最终发布门槛

- [x] Standard 最终 profile 已合入，路径和 SHA 与正式评测记录对应；
- [x] Plus profile 保持现有已验证版本；
- [x] planning / vla / attach 规则与 profile 一致；
- [ ] Standard / Plus evaluator 和 OpenPI 执行链完成逐行合并；
- [ ] 七专家 bank 能加载，七个路由全部通过；
- [ ] 最终 norm stats 来自实际发布 bank；
- [ ] 公开 manifest 不含本机绝对路径；
- [ ] 代码、模型、数据的许可证和上游归属明确；
- [ ] 代码仓库不含 checkpoint、数据、日志、视频、凭据和个人路径；
- [ ] Standard 与 Plus 各完成一次全新环境最小评测；
- [ ] 语法检查和 `git diff --check` 全部通过；
- [ ] 新 clone 冷启动通过后再推送。

## 9. 2026-11-28 推送前审计状态

本次代码审计已经完成：

- [x] 面向用户的产品名、TUI、Python distribution metadata 和主环境名称统一为 `EMERGE-Harness` / `EmergeHarness`；
- [x] Standard 最终 profile 以稳定名称 `robot/profiles/libero_7skills_mujoco.md` 合入，并保持正式评测 SHA；
- [x] planning / vla / attach 三份 skill 规则与最终实验版本逐文件校验一致；
- [x] 内部 backend 开关统一为 `EMERGE_HARNESS_BACKEND`；
- [x] 保留真实的 GitHub 组织 URL `github.com/EMERGE-Policy/...`，不把组织名误改成不存在的地址；
- [x] 将 Python 3.12 不兼容的 `hydra-core==1.2.0` 更新到兼容的 1.3 系列；
- [x] 修复 LIBERO-Plus `--help` 在参数解析前强制加载 ImageMagick 的问题；
- [x] Standard / Plus evaluator 与服务启动器默认使用 VLA 七专家 bank，WAM 保留为显式可选后端；
- [x] OpenPI 服务默认使用 `training/vla/.venv/bin/python`，与公开安装流程一致；
- [x] 删除与最终 bank 不一致的旧默认 `norm_stats.json`，训练改为显式提供统计路径；
- [x] README 训练命令显式贯穿 `asset_id`，避免加载错误统计；
- [x] 删除指向不存在的 LIBERO-Pro evaluator README 链接；
- [x] Python 语法、Shell 语法、JSON、TOML、Markdown 本地链接、CLI `--help` 和公开路径检查通过。

以下项目仍然阻止最终推送：

- [ ] 完成第 3.3 节六个评测与执行链文件的逐行合并；
- [x] 确认并添加根 `LICENSE`；
- [ ] 确认模型和数据发布地址、不可变 revision、校验和及许可证；
- [ ] 增加 manifest / routing / profile / evaluator 的自动化 smoke tests；
- [ ] 使用 Hydra 1.3 的全新 `EmergeHarness` 环境完成 Standard 与 Plus 最小 episode；
- [ ] 完成全新 clone、全新模型下载目录下的冷启动。

