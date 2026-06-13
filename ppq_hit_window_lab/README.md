# PPQ Hit-Window Lab

这个目录用于独立实验“按击球帧时间窗口重构训练数据”。它只读取原始数据集，不修改 `ppq_tcn_dataset` 里的任何文件。

## 为什么创建这个目录

当前训练数据来自手工击球帧附近的极窄窗口，大多数骨架片段只有 10 或 11 帧。这个窗口可以看到击球瞬间，但不太够覆盖准备、引拍、击球、随挥这些动作阶段。直接把这种短序列喂给 `seq_len=48` 或 `seq_len=128` 的模型，会产生大量 padding，让模型更容易学到视频风格、截断模式或验证泄漏，而不是真正的动作轨迹。

本目录的默认策略是用真实时间切窗口：

- 击球帧前 `400ms`
- 击球帧后 `400ms`
- 统一重采样为 `T=48`

这样 30fps 视频约覆盖 25 个原始帧，60fps 视频约覆盖 49 个原始帧，再统一映射到 48 个时间步。它比固定前后 5 帧更公平，因为不同 FPS 的视频会覆盖相近的真实动作时间。

## 目录结构

- `configs/hit800ms_t48.json`: 默认配置。
- `src/build_hit_window_manifest.py`: 生成 hit-window manifest。
- `src/build_training_dataset.py`: 从视频帧缓存 pose，并生成真正可训练的 48 帧骨架窗口。
- `src/quality_check.py`: 检查样本数、源文件、帧索引和质量标记。
- `src/split_preview.py`: 预览 `stratified_group` 和 3 折 `stratified_group_kfold`。
- `src/render_window_qc.py`: 从生成后的窗口数据抽样渲染骨架叠图。
- `docs/dataset_strategy.md`: 中文策略说明。
- `artifacts/`: 生成的 manifest、统计和报告。
- `data/pose_cache/`: 每个视频帧的 OpenPose body 缓存。
- `data/skeleton_windows/`: 插值后的 48 帧骨架窗口。

## 使用方式

在项目根目录 `D:\work\ppq` 下运行：

```powershell
python ppq_hit_window_lab/src/build_hit_window_manifest.py
python ppq_hit_window_lab/src/quality_check.py
python ppq_hit_window_lab/src/split_preview.py
```

生成结果默认写入：

```text
ppq_hit_window_lab/artifacts/
```

生成真正可训练的数据集前，建议先干跑确认工作量：

```powershell
python ppq_hit_window_lab/src/build_training_dataset.py --dry_run
```

当前 `hit800ms_t48` 全量需要缓存约 `77,498` 个唯一视频帧的姿态。全量生成会比较久，因为要跑 OpenPose；可以先跑小样本烟测：

```powershell
python ppq_hit_window_lab/src/build_training_dataset.py --limit_samples 1 --output_name hit800ms_t48_smoke1 --overwrite_cache --overwrite_windows
python ppq_hit_window_lab/src/render_window_qc.py --dataset ppq_hit_window_lab/artifacts/hit800ms_t48_smoke1_dataset.json --num_samples 1 --overwrite
```

全量生成命令：

```powershell
python ppq_hit_window_lab/src/build_training_dataset.py --overwrite_windows
```

全量生成后会得到：

- `artifacts/hit800ms_t48_full_dataset.json`
- `artifacts/hit800ms_t48_clean_dataset.json`
- `artifacts/hit800ms_t48_dataset.json`，默认指向 clean 视图
- `artifacts/hit800ms_t48_training_quality_report.md`

## 重要边界

- 不抽帧。
- 不重新跑 OpenPose。
- 不复制或改写原始视频、hit docs、annotation 或骨架 JSON。
- manifest 阶段只生成“新的训练视角”：每个击球点应该读哪些视频帧、窗口时间是多少、质量标记是什么。
- training dataset 阶段会在本目录内生成新的 pose cache 和 48 帧 skeleton window，不写入原数据集目录。
