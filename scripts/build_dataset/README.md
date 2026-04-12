# build_dataset 使用说明

本目录脚本用于生成可训练/可验证的数据索引，以及从新视频构建验证集。

## 在项目中的作用

- 维护 `ppq_tcn_dataset/annotations` 下的核心标注文件
- 将分段骨架 `skeleton_sequence.json` 汇总为训练可直接读取的样本列表
- 为新增验证视频自动分配 `video_id`，并串联抽帧、骨架生成、验证集标注生成

## 脚本说明

### 1) build_dataset_annotations.py

用途: 扫描 `ppq_tcn_dataset/raw_data/frames/segments`，读取
`label_map.json` 与 `segment_label_map.json`，生成训练用样本文件。

常用命令（项目根目录执行）:

```bash
python scripts/build_dataset/build_dataset_annotations.py
```

常用参数:

- `--output`: 输出数据集 json（默认 `ppq_tcn_dataset/annotations/dataset.json`）
- `--summary`: 输出统计 json（默认 `ppq_tcn_dataset/annotations/dataset_summary.json`）
- `--include_missing`: 在 summary 里附带缺失视频映射/缺失骨架文件列表

示例:

```bash
python scripts/build_dataset/build_dataset_annotations.py --include_missing
```

### 2) build_validation_dataset_20260306.py

用途: 从 `ppq_tcn_dataset/raw_data/2026-3-6_video_data` 的中文文件名视频与 `*_hits.txt`
自动构建验证数据流程，包括:

1. 拷贝视频和击球文档到标准目录
2. 自动分配新的 `video_id`
3. 抽取击球分段帧
4. 生成每段 `skeleton_sequence.json`
5. 生成验证集标注

常用命令（完整流程）:

```bash
python scripts/build_dataset/build_validation_dataset_20260306.py --include_hands --strategy largest_first
```

常用参数:

- `--dry_run`: 只生成计划，不落盘修改
- `--skip_extract`: 跳过分段抽帧
- `--skip_skeleton`: 跳过骨架生成
- `--pre_frames`: 每次击球前取多少帧（默认 5）
- `--post_frames`: 每次击球后取多少帧（默认 4）
- `--overwrite_skeleton`: 覆盖已存在骨架文件
- `--strategy`: 人体选择策略（`largest_first`/`center_first`/`fixed_index`/`point_first`）
- `--fixed_index`: 当策略为 `fixed_index` 时使用
- `--point x y`: 当策略为 `point_first` 时，给全局点击点
- `--point_map`: 每个 `video_id` 的点位映射 json
- `--interactive_point`: 缺少点位时逐视频交互点击
- `--from_plan`: 从已有计划文件继续执行

输出文件（默认）:

- `ppq_tcn_dataset/annotations/dataset_val_20260306.json`
- `ppq_tcn_dataset/annotations/dataset_val_20260306_summary.json`
- `ppq_tcn_dataset/annotations/validation_20260306_plan.json`
- 若 `strategy=point_first`，还会写 `validation_20260306_points_used.json`

### 3) run_datatemp_pipeline.py（新增一体化入口）

用途: 面向 Datatemp 新批数据的一体化流程，串联:

1. 从 `Datatemp/<label>/` 注入视频到标准目录并续 `video_id`
2. 复制对应 `*_hits.txt` 到 `raw_data/hit_docs`（缺失则跳过并报告）
3. 按击球点抽帧分段（默认前 5 后 4，共 10 帧）
4. 骨架提取（支持 `point_first`，可逐视频交互选点）
5. 刷新全量 `dataset.json` 和 `dataset_summary.json`

常用命令（推荐使用你指定解释器）:

```bash
D:\opt\module\software\anaconda\envs\openmmlab\python.exe scripts/build_dataset/run_datatemp_pipeline.py --datatemp_root Datatemp --strategy point_first --interactive_point --pre_frames 5 --post_frames 4 --include_hands --include_missing
```

常用参数:

- `--dry_run`: 仅生成导入计划，不改动文件
- `--skip_extract` / `--skip_skeleton` / `--skip_dataset`: 分阶段跳过
- `--pre_frames` / `--post_frames`: 抽帧窗口控制
- `--strategy`: 人体选择策略（默认 `point_first`）
- `--interactive_point`: 每个新视频首段首帧手动点击一次点位
- `--point` / `--point_map`: 非交互点位输入
- `--overwrite_skeleton`: 覆盖已有骨架
- `--plan_name`: 导入计划输出名（默认 `datatemp_pipeline_plan.json`）

说明:

- 当 Datatemp 里存在无 hits 的视频时，脚本会导入视频并更新映射，但该视频会在抽帧阶段被跳过并在计划中记录。
- `point_first` 的点位将保存为 `ppq_tcn_dataset/annotations/datatemp_points_used.json`（若本次有点位）。

### 4) package_validation_dataset.py

用途: 将验证集相关文件打包为单独 zip，包含:

- 验证集标注文件
- 标注里引用到的 `skeleton_sequence.json`
- 验证集子集版 `segment_label_map_val_20260306.json`

常用命令:

```bash
python scripts/build_dataset/package_validation_dataset.py --include-plan
```

常用参数:

- `--dataset` / `--summary` / `--points` / `--plan`: 指定 annotations 下文件名
- `--include-plan`: 打包计划文件
- `--dest`: zip 输出路径（默认项目根下 `ppq_tcn_dataset_validation_20260306.zip`）
- `--dry-run`: 仅统计不生成 zip

## 典型使用流程

1. 先构建或更新验证集:

```bash
python scripts/build_dataset/build_validation_dataset_20260306.py --include_hands
```

如果你是处理 Datatemp 新批次数据，优先使用一体化入口:

```bash
D:\opt\module\software\anaconda\envs\openmmlab\python.exe scripts/build_dataset/run_datatemp_pipeline.py --datatemp_root Datatemp --strategy point_first --interactive_point --include_hands --include_missing
```

2. 再刷新全量训练索引:

```bash
python scripts/build_dataset/build_dataset_annotations.py --include_missing
```

3. 最后打包验证集用于共享或归档:

```bash
python scripts/build_dataset/package_validation_dataset.py --include-plan
```
