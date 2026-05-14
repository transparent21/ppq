# ST-GCN 不同划分策略结果总览（40 Epoch）

## 对比范围

本对比基于同一模型与主要超参数：
- 模型：ST-GCN
- Epoch：40
- Batch size：32
- 学习率：1e-3
- 权重衰减：1e-4
- seed：42
- AMP：开启
- 本次结果目录：runs/2

## 核心结果对比

| 划分策略 | best epoch | best val acc | best val macro F1 | final val macro F1 |
|---|---:|---:|---:|---:|
| fixed_videos（每类最少样本 video） | 27 | 0.3248 | 0.3333 | 0.2611 |
| random | 37 | 0.9745 | 0.9749 | 0.9719 |
| stratified | 32 | 0.9632 | 0.9668 | 0.9630 |
| group_random | 1 | 0.6535 | 0.4572 | 0.3538 |
| group_kfold (fold0) | 1 | 0.6535 | 0.4572 | 0.3538 |

## 结论解读

- 本批次新数据下，stratified 与 random 仍是最高指标区间。
- group_random 与 group_kfold(fold0) 结果一致，说明该 fold 划分与随机分组在当前 seed 下重合。
- fixed_videos 仍为压力测试场景，宏 F1 相对较低。
