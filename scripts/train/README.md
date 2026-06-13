# train 使用说明

本目录脚本用于训练和评估乒乓球动作骨架分类模型。

## 在项目中的作用

- 从 `annotations` 的数据索引加载骨架序列
- 构建训练/验证划分并训练分类模型（TCN / ST-GCN / Transformer）
- 输出训练历史、最佳模型、混淆矩阵，供你比较模型效果

## 脚本

### train_skeleton_action_classifier.py

常用命令（项目根目录执行）:

```bash
python scripts/train/train_skeleton_action_classifier.py --epochs 40 --batch_size 32 --num_workers 2 --model tcn --deduplicate --output_dir runs/skeleton_action_tcn
```

## 关键参数

- `--annotation_files`: 输入标注列表（可传多个）
- `--val_plan`: 固定验证集划分文件
- `--explicit_val_video_ids`: 手动指定验证视频 id
- `--split_method`: 划分方式，支持 `fixed_videos` / `random` / `stratified` / `group_random` / `group_kfold` / `stratified_group` / `stratified_group_kfold`
- `--val_ratio`: 验证集比例（用于 `random` / `stratified` / `group_random` / `stratified_group`）
- `--n_splits`: K 折数量（用于 `group_kfold` / `stratified_group_kfold`）
- `--fold_index`: 当前 fold 编号（用于 `group_kfold` / `stratified_group_kfold`）
- `--group_key`: 分组字段，默认 `video_id`（用于 group-based 划分）
- `--seq_len`: 序列长度
- `--conf_threshold`: 关键点置信度阈值
- `--deduplicate`: 去重样本
- `--model`: `tcn` / `stgcn` / `transformer` / `tskel_mamba`
- `--model_kwargs`: 模型额外参数（JSON 字符串）
- `--epochs` / `--batch_size` / `--lr` / `--weight_decay`: 训练超参数
- `--use_weighted_sampler`: 使用加权采样
- `--disable_class_weight`: 关闭类别权重
- `--amp`: 混合精度训练
- `--device`: 训练设备（如 `cuda`、`cpu`）
- `--output_dir`: 输出目录
- `--checkpoint`: 加载已有模型
- `--eval_only`: 仅评估

## 训练示例

### 1) TCN 基线

```bash
python scripts/train/train_skeleton_action_classifier.py --model tcn --deduplicate --output_dir runs/skeleton_action_tcn
```

### 1.1) 一键复现实验（least-sample fixed split + ST-GCN）

```bash
python scripts/run_stgcn_least_sample_fixed_split.py --amp
```

该命令会先生成 `ppq_tcn_dataset/annotations/validation_least_sample_plan.json`，再运行 ST-GCN 的 40 epoch 固定划分训练，输出到 `runs/skeleton_action_stgcn_least_sample_fixed_40ep`。

### 1.2) 划分方式示例

- `stratified_group`（默认，推荐；按 `video_id` 防泄漏，并尽量按 label 保持验证集比例）:
```bash
python scripts/train/train_skeleton_action_classifier.py --split_method stratified_group --val_ratio 0.2 --deduplicate
```

- `stratified_group_kfold`（推荐用于更稳健评估，按 `video_id` 防泄漏的分层 K 折）:
```bash
python scripts/train/train_skeleton_action_classifier.py --split_method stratified_group_kfold --n_splits 3 --fold_index 0 --deduplicate
```

- `group_random`（防泄漏，但不保证类别均衡）:
```bash
python scripts/train/train_skeleton_action_classifier.py --split_method group_random --val_ratio 0.2 --deduplicate
```

- `stratified`（按 label 分层）:
```bash
python scripts/train/train_skeleton_action_classifier.py --split_method stratified --val_ratio 0.2 --deduplicate
```

- `random`（按样本随机）:
```bash
python scripts/train/train_skeleton_action_classifier.py --split_method random --val_ratio 0.2 --deduplicate
```

- `fixed_videos`（固定 video_id）:
```bash
python scripts/train/train_skeleton_action_classifier.py --split_method fixed_videos --explicit_val_video_ids 019 020 021 022 023 024 025 026 --deduplicate
```

- `group_kfold`（按 video_id K 折）:
```bash
python scripts/train/train_skeleton_action_classifier.py --split_method group_kfold --n_splits 5 --fold_index 0 --deduplicate
```

### 2) ST-GCN

```bash
python scripts/train/train_skeleton_action_classifier.py --model stgcn --deduplicate --output_dir runs/skeleton_action_stgcn
```

### 3) Transformer

```bash
python scripts/train/train_skeleton_action_classifier.py --model transformer --deduplicate --output_dir runs/skeleton_action_transformer
```

### 3.1) TSkel-Mamba（新增）

```bash
python scripts/train/train_skeleton_action_classifier.py --model tskel_mamba --model_kwargs '{"d_model":256,"num_layers":6,"expand":2,"kernel_size":5,"dropout":0.2}' --deduplicate --output_dir runs/skeleton_action_tskel_mamba
```

说明：
- 该模型保持与现有数据输入一致（`[B,T,J,C]` + mask），便于与 TCN/ST-GCN 做同口径对比。
- 推荐优先使用 `stratified_group` 或 `stratified_group_kfold`。`random` / `stratified` 只适合做泄漏对照，不适合作为最终报告分数。

### 3.2) TT-PAMamba（相位感知乒乓球骨架模型）

```bash
python scripts/train/run_tt_pamamba.py --python_exe D:\opt\module\software\anaconda\envs\openmmlab\python.exe --amp
```

等价的直接训练命令：

```bash
python scripts/train/train_skeleton_action_classifier.py --model tt_pamamba --split_method stratified_group --seq_len 128 --deduplicate --model_kwargs '{"d_model":192,"spatial_layers":2,"temporal_layers":3,"dropout":0.2}'
```

说明：
- 模型输入仍然是现有 `[B,T,J,3]`，其中 `x/y` 已在 data loader 中做 body-centric normalization，第三维为置信度。
- 模型内部派生 velocity、acceleration、bone vector、bone length、wrist/elbow speed、arm angle，不引入额外模态。
- 当前版本已实现 dominant-arm graph、phase-aware MTI、joint-level/part-level temporal scan 和轻量频域速度分支。
- 自监督预训练、PoseC3D/heatmap teacher 和蒸馏尚未实现，建议作为下一轮迭代。

### 3.3) 多策略一键运行（TSkel-Mamba）

```bash
python scripts/train/run_tskel_mamba_multistrategy.py --amp --deduplicate --strategies group_random stratified fixed_videos
```

可选参数：
- `--strategies`: 支持 `fixed_videos` / `random` / `stratified` / `group_random` / `group_kfold` / `stratified_group` / `stratified_group_kfold`
- `--val_plan`: 固定划分文件（仅 `fixed_videos` 生效）
- `--model_kwargs`: TSkel-Mamba 参数 JSON
- `--dry_run`: 只生成 manifest 不执行训练

### 4) 仅评估

```bash
python scripts/train/train_skeleton_action_classifier.py --eval_only --model tcn --checkpoint runs/skeleton_action_tcn/best.pt --deduplicate --output_dir runs/skeleton_action_eval
```

## 输出产物

训练/评估完成后，`--output_dir` 下通常包含:

- `models_available.json`: 可用模型清单
- `dataset_meta.json`: 数据统计与划分信息
- `history.json`: 各 epoch 指标
- `best.pt`: 最优模型权重
- `best_confusion_matrix.csv` 或 `eval_confusion_matrix.csv`: 混淆矩阵

## 运行前检查

你当前终端历史里出现过 `ModuleNotFoundError: No module named 'torch'`，说明当前环境缺少 PyTorch 或环境未激活。

先确认:

```bash
pip install -r requirements.txt
```

如果你用 conda，请先激活安装了 torch 的环境，再执行训练脚本。
