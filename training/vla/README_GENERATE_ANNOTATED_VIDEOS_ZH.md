# LIBERO 高清标注视频生成说明

本文档用于“根据 LIBERO HDF5 和 JSON 标注生成带 `skill`、`local instruction` 字幕的视频”。

## 1. 流程与脚本

推荐流程：

1. 从 HDF5 读取每帧 MuJoCo `states`；
2. 使用 LIBERO/MuJoCo 直接重新渲染为 512×512；
3. 按 JSON 的帧区间选择和裁剪典型片段；
4. 自动选择字幕顶部或底部；
5. 烧录 `SKILL` 和 local instruction；
6. 输出兼容电脑、浏览器和手机的 `H.264 + yuv420p` MP4。

涉及的文件：

```text
scripts/rerender_libero_hdf5_videos.py       主入口
scripts/_libero_rerender_worker.py           MuJoCo 渲染 worker，一般不直接运行
scripts/generate_typical_skill_videos.py      视频裁剪和字幕
scripts/requirements_libero_video.txt         视频环境依赖
```

不要把 HDF5 自带的 128×128 `obs/agentview_rgb` 放大后当作高清结果。真正的高清结果来自 `states` 重渲染。

## 2. 输入数据

从以下目录运行本文所有项目命令：

```bash
cd /path/to/EMERGE-Harness/training/vla
```

### HDF5

放到默认路径：

```text
datasets/libero_official_hdf5
```

HDF5 至少需要包含：

```text
data/demo_N/states
data.attrs["bddl_file_name"]
```

### JSON 标注

放到默认路径：

```text
data_split_json/libero_40tasks
```

目录结构：

```text
data_split_json/libero_40tasks/<suite>/<task>/demo_N.json
```

每段标注至少包含：

```json
{
  "fps": 20,
  "total_frames": 300,
  "segments": [
    {
      "start_frame": 50,
      "end_frame": 90,
      "skill": "pick",
      "task": "Pick up the black bowl."
    }
  ]
}
```

也兼容转换后的字段：

- `primary_action_verb` 代替 `skill`；
- `local_instruction` 代替 `task`。

## 3. 创建视频环境

在 Ubuntu/Debian 服务器上按顺序执行：

```bash
# 1. 初始化项目内的 LIBERO-plus
cd /path/to/EMERGE-Harness
git submodule update --init third_party/libero_plus

# 2. 创建独立环境并安装视频脚本的全部依赖
cd training/vla
conda create -y -p .venv-video python=3.8
conda activate "$PWD/.venv-video"
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r scripts/requirements_libero_video.txt
python -m pip install -e ../../third_party/libero_plus

# 3. 检查环境
python -c "import h5py, imageio_ffmpeg, libero, mujoco, numpy, robosuite; print('video environment: OK')"
command -v xvfb-run
```

`No private macro file found` 是 robosuite 的可选配置警告，可以忽略。

## 4. 生成视频

以下命令仍从 `training/vla` 目录执行。

### 4.1 检查数据映射

不渲染，只检查 HDF5、JSON、demo 和 BDDL 是否能对应：

```bash
.venv-video/bin/python scripts/rerender_libero_hdf5_videos.py \
  --hdf5-root datasets/libero_official_hdf5 \
  --annotations data_split_json/libero_40tasks \
  --output outputs/typical_skill_videos_hq \
  --per-skill 3 \
  --width 512 \
  --height 512 \
  --libero-repo ../../third_party/libero_plus \
  --renderer-python .venv-video/bin/python \
  --dry-run
```

当前数据有 7 种 skill，每种 3 条，应该显示选择了 21 条轨迹。

### 4.2 先生成一条测试轨迹

```bash
.venv-video/bin/python scripts/rerender_libero_hdf5_videos.py \
  --hdf5-root datasets/libero_official_hdf5 \
  --annotations data_split_json/libero_40tasks \
  --output outputs/libero_hq_smoke \
  --raw-output outputs/libero_hq_smoke_source \
  --per-skill 3 \
  --width 512 \
  --height 512 \
  --libero-repo ../../third_party/libero_plus \
  --renderer-python .venv-video/bin/python \
  --limit 1 \
  --source-only \
  --overwrite
```

先确认测试视频方向、分辨率和画质正确，再生成全部视频。

### 4.3 正式生成全部字幕视频

```bash
.venv-video/bin/python scripts/rerender_libero_hdf5_videos.py \
  --hdf5-root datasets/libero_official_hdf5 \
  --annotations data_split_json/libero_40tasks \
  --output outputs/typical_skill_videos_hq \
  --per-skill 3 \
  --width 512 \
  --height 512 \
  --subtitle-position auto \
  --libero-repo ../../third_party/libero_plus \
  --renderer-python .venv-video/bin/python
```

需要替换已有结果时添加：

```text
--overwrite
```

CPU 重渲染会比导出 128×128 RGB 慢，这是正常现象。

## 5. 输出与交付

最终字幕视频：

```text
outputs/typical_skill_videos_hq/
├── close/       3 条
├── insert/      3 条
├── open/        3 条
├── pick/        3 条
├── place/       3 条
├── push/        3 条
├── turn/        3 条
└── manifest.json
```

高清完整轨迹：

```text
outputs/typical_skill_videos_hq_source/
```

通常只需交付：

```text
outputs/typical_skill_videos_hq/
```

## 6. 只重新生成字幕

如果 `_source` 中已经有高清完整轨迹，无需重新运行 MuJoCo：

```bash
.venv-video/bin/python scripts/generate_typical_skill_videos.py \
  --annotations data_split_json/libero_40tasks \
  --videos outputs/typical_skill_videos_hq_source \
  --output outputs/typical_skill_videos_hq \
  --per-skill 3 \
  --scale 1 \
  --subtitle-position auto \
  --pixel-format yuv420p \
  --crf 10 \
  --preset slow \
  --overwrite
```

高清源已经是 512×512，因此必须使用 `--scale 1`，不要使用 `--scale 4`。

## 7. 只生成指定 skill

例如只生成 `pick` 和 `place`：

```bash
.venv-video/bin/python scripts/rerender_libero_hdf5_videos.py \
  --hdf5-root datasets/libero_official_hdf5 \
  --annotations data_split_json/libero_40tasks \
  --output outputs/pick_place_videos_hq \
  --per-skill 3 \
  --skills pick place \
  --width 512 \
  --height 512 \
  --libero-repo ../../third_party/libero_plus \
  --renderer-python .venv-video/bin/python
```

修改 `--per-skill` 可以控制每种 skill 的视频数量。

## 8. 验收
人工抽查：

- 画面是 512×512，并且方向正确；
- 物体纹理清晰，不是 128×128 插值放大；
- 字幕同时包含 `SKILL` 和 local instruction；
- 字幕没有遮挡主要操作区域；
- 手机和电脑都能播放；
- 最终编码为 H.264，像素格式为 `yuv420p`；
