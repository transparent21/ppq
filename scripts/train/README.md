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
- `--seq_len`: 序列长度
- `--conf_threshold`: 关键点置信度阈值
- `--deduplicate`: 去重样本
- `--model`: `tcn` / `stgcn` / `transformer`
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

### 2) ST-GCN

```bash
python scripts/train/train_skeleton_action_classifier.py --model stgcn --deduplicate --output_dir runs/skeleton_action_stgcn
```

### 3) Transformer

```bash
python scripts/train/train_skeleton_action_classifier.py --model transformer --deduplicate --output_dir runs/skeleton_action_transformer
```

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
