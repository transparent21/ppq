# ppq_tcn_dataset 使用说明

本目录包含乒乓球动作分段数据及其骨架序列标注，配合 `annotations` 与 `raw_data/frames/segments` 中的 `skeleton_sequence.json` 使用。

## 目录结构（简要）
- `annotations/`
  - `label_map.json`：动作类别到编号的映射。
  - `segment_label_map.json`：视频编号（如 `012`）到动作编号的映射。
  - `dataset.json`：可直接用于训练/评估的样本列表（仅包含已生成 `skeleton_sequence.json` 的分段）。
  - `dataset_summary.json`：数据集统计信息（样本总数、按 label 与视频分布）。
- `raw_data/frames/segments/`
  - 分段帧目录（如 `012/012_0001/`），每个分段目录内包含 `skeleton_sequence.json`。
- `raw_data/videos/`
  - 原始视频（按动作分类子目录）。

## 标注文件说明

### 1) `annotations/label_map.json`
动作类别与编号的映射，例如：
```json
{
  "forehand-drive": 0,
  "backhand-block": 1,
  "backhand-flick": 2,
  "backhand-topspin": 3,
  "forehand-flick": 4,
  "forehand-lob": 5,
  "forehand-topspin": 6
}
```

### 2) `annotations/segment_label_map.json`
视频编号与动作编号的映射，例如：
```json
{
  "012": 0,
  "014": 4
}
```

### 3) `annotations/dataset.json`
每条样本对应一个分段目录，字段示例：
```json
{
  "video_id": "012",
  "segment_id": "012_0001",
  "skeleton_path": "ppq_tcn_dataset/raw_data/frames/segments/012/012_0001/skeleton_sequence.json",
  "label": 0,
  "label_name": "forehand-drive"
}
```

### 4) `annotations/dataset_summary.json`
统计信息，包含样本数、各 label 分布、各视频分布。

## skeleton_sequence.json 格式
每个分段目录下的骨架序列文件，格式示例：
```json
{
  "segment_id": "012_0001",
  "video_id": "012",
  "strategy": "largest_first",
  "frames": [
    {
      "filename": "frame_000339.png",
      "person_bbox": [x, y, w, h],
      "body": [[x, y, score], ...],
      "hands": {
        "left": [[x, y, score], ...],
        "right": [[x, y, score], ...]
      }
    }
  ]
}
```

## 典型使用流程

### 1) 生成骨架序列（如需要）
在项目根目录执行：
```bash
python scripts/generate_skeleton_sequences.py --video_id 012 --strategy point_first --point_img ppq_tcn_dataset/raw_data/frames/segments/012/012_0001/frame_000403.png --include_hands --overwrite
```

### 2) 生成数据集索引
```bash
python scripts/build_dataset_annotations.py
```

### 3) 读取数据集
```python
import json
with open('ppq_tcn_dataset/annotations/dataset.json', encoding='utf-8') as f:
    samples = json.load(f)
print(len(samples), samples[0])
```

## 注意事项
- `dataset.json` 只包含已生成 `skeleton_sequence.json` 的分段。
- 若新增或重算骨架序列，请重新运行 `build_dataset_annotations.py`。
- `raw_data/videos` 与 `raw_data/frames/segments` 中的图片/视频较大，打包时可按需排除。

## 躯干骨架动作分类训练（PyTorch）

新增训练脚本：`scripts/train/train_skeleton_action_classifier.py`。

当前默认只读取：
- `ppq_tcn_dataset/annotations/dataset.json`

并默认使用 `group_random` 划分方式（按 `video_id` 分组抽取验证集）。

### 1) 训练基线模型（TCN）
```bash
python scripts/train/train_skeleton_action_classifier.py \
  --epochs 40 \
  --batch_size 32 \
  --num_workers 2 \
  --model tcn \
  --deduplicate \
  --output_dir runs/skeleton_action_tcn

or

python scripts/train_skeleton_action_classifier.py --epochs 40 --batch_size 32 --num_workers 2 --model tcn --deduplicate --output_dir runs/skeleton_action_tcn
```

### 2) 训练前沿候选模型
- ST-GCN:
```bash
python scripts/train/train_skeleton_action_classifier.py --model stgcn --deduplicate --output_dir runs/skeleton_action_stgcn
```
- Skeleton Transformer:
```bash
python scripts/train/train_skeleton_action_classifier.py --model transformer --deduplicate --output_dir runs/skeleton_action_transformer
```

### 3) 仅评估（使用训练好的 checkpoint）
```bash
python scripts/train/train_skeleton_action_classifier.py \
  --eval_only \
  --model tcn \
  --checkpoint runs/skeleton_action_tcn/best.pt \
  --deduplicate \
  --output_dir runs/skeleton_action_eval

### 4) 多种训练/验证划分方式

- 固定视频划分（你提供验证视频 id）:
```bash
python scripts/train/train_skeleton_action_classifier.py --split_method fixed_videos --explicit_val_video_ids 019 020 021 022 023 024 025 026 --deduplicate
```

- 随机划分:
```bash
python scripts/train/train_skeleton_action_classifier.py --split_method random --val_ratio 0.2 --deduplicate
```

- 分层划分（按 label）:
```bash
python scripts/train/train_skeleton_action_classifier.py --split_method stratified --val_ratio 0.2 --deduplicate
```

- 按视频分组随机划分（默认）:
```bash
python scripts/train/train_skeleton_action_classifier.py --split_method group_random --val_ratio 0.2 --deduplicate
```

- 按视频分组 K 折划分:
```bash
python scripts/train/train_skeleton_action_classifier.py --split_method group_kfold --n_splits 5 --fold_index 0 --deduplicate
```
```

输出目录将包含：
- `dataset_meta.json`（样本数、类别分布、固定划分信息）
- `history.json`（每轮 loss/accuracy/macro-F1）
- `best.pt`（最优模型）
- `best_confusion_matrix.csv` 或 `eval_confusion_matrix.csv`（混淆矩阵）
