# MST-GCN 复现与多策略训练报告（2026-05-05）

## 1. 目标与前提

- 目标：基于单模态骨架数据复现 MST-GCN，并使用多种划分策略训练。
- 约束：无“人-球台相对位置”模态，因此仅使用骨架坐标。
- 训练环境：`D:/opt/module/software/anaconda/envs/openmmlab/python.exe`

## 2. 实现内容（已完成）

### 2.1 模型结构（单模态）

- 模型名称：`MSTGCNClassifier`（单模态版）
- 输入：`[B, T, J, C]`，其中 `J=18`，`C=3(x_rel, y_rel, conf)`
- 模块：Feature Embedding → 4 个 ST-Block → 分类头
- ST-Block = 自适应 GCN + MS-TCN
- 时间维度下采样：每个 block stride=2，总下采样 2^4
- MS-TCN 实现：通道均分为 3 段，分别进行 1×1 / 3×1 / 7×1 卷积后拼接

实现位置：
- `src/action_models.py`
- 训练入口：`scripts/train/train_skeleton_action_classifier.py`

### 2.2 训练配置（按论文要求）

- 训练轮次：60
- Batch size：32
- Optimizer：SGD（momentum=0.9）
- Weight decay：0.0001
- 序列长度：128
- 划分策略：`fixed_videos`, `random`, `stratified`, `group_random`, `group_kfold(5 folds)`

运行入口：
- `scripts/train/run_mstgcn_multistrategy.py`

## 3. 未实现内容（受数据约束）

- 双模态输入（人体骨架 + 人-球台相对位置）未实现。
- 相对位置特征的计算方式（重心→球台中心向量）无法复现。
- 论文的 P2A 数据集不可用，仅使用当前仓库的骨架数据集。
- 论文训练硬件（2×3090）不可对齐。

## 4. 多策略训练结果摘要（Best val macro F1）

| 策略 | Best val macro F1 | 备注 |
|---|---:|---|
| fixed_videos | 0.4964 | least-sample plan |
| random | 0.8986 | 同分布随机划分 |
| stratified | 0.9020 | 同分布分层划分 |
| group_random | 0.4477 | 跨视频泛化较弱 |
| group_kfold fold0 | 0.4477 | 与 group_random 接近 |
| group_kfold fold1 | 0.4476 |  |
| group_kfold fold2 | 0.3980 | val loss 出现 nan |
| group_kfold fold3 | 0.3648 |  |
| group_kfold fold4 | 0.3245 |  |

## 5. 运行命令（复现）

```bash
D:/opt/module/software/anaconda/envs/openmmlab/python.exe scripts/train/run_mstgcn_multistrategy.py
```

输出清单：
- `runs/skeleton_action_mstgcn_fixed_videos_60ep`
- `runs/skeleton_action_mstgcn_random_60ep`
- `runs/skeleton_action_mstgcn_stratified_60ep`
- `runs/skeleton_action_mstgcn_group_random_60ep`
- `runs/skeleton_action_mstgcn_group_kfold_fold0_60ep`
- `runs/skeleton_action_mstgcn_group_kfold_fold1_60ep`
- `runs/skeleton_action_mstgcn_group_kfold_fold2_60ep`
- `runs/skeleton_action_mstgcn_group_kfold_fold3_60ep`
- `runs/skeleton_action_mstgcn_group_kfold_fold4_60ep`
- 训练清单：`runs/skeleton_action_mstgcn_multistrategy_manifest.json`

## 6. 关键观察

- 同分布策略（random/stratified）表现显著高于跨视频策略（group_random/group_kfold）。
- group_kfold 的 fold2 出现 `val loss = nan`，建议后续排查该 fold 的数据分布与缺失样本。
- 在单模态条件下，MST-GCN 能稳定训练，但跨视频泛化仍是主要瓶颈。

## 7. 已实现 / 未实现总结

**已实现：**
- MST-GCN 单模态结构（自适应 GCN + MS-TCN）
- 4 个 ST-Block 堆叠、时间维度下采样
- 60 epoch、SGD 训练配置
- 全部策略训练（含 5 折 group_kfold）

**未实现：**
- 相对位置模态与双模态拼接
- 论文指定数据集与硬件对齐
- 相对位置特征计算公式
