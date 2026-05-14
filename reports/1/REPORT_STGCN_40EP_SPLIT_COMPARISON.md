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

## 核心结果对比

| 划分策略 | best epoch | best val acc | best val macro F1 | final val macro F1 |
|---|---:|---:|---:|---:|
| fixed_videos（每类最少样本 video） | 1 | 0.4722 | 0.3339 | 0.1633 |
| random | 29 | 0.9837 | 0.9754 | 0.9615 |
| stratified | 29 | 0.9837 | 0.9803 | 0.9668 |
| group_random | 1 | 0.4725 | 0.1596 | 0.1128 |
| group_kfold (fold0) | 1 | 0.4725 | 0.1596 | 0.1128 |

## 结论解读

- **样本级划分（random/stratified）**：指标非常高，说明模型对“同分布样本”识别能力强。
- **按视频分组划分（group_random/group_kfold-fold0）**：指标显著下降，说明跨视频域偏移明显，泛化更难。
- **固定最少样本视频划分（fixed_videos）**：介于两者之间但更偏难，体现了“少样本 + 跨视频”的压力测试特征。

## 建议

1. 若目标是做模型结构对比，优先用 `stratified` 作为主线基准。
2. 若目标是贴近部署泛化，必须增加 `group_kfold` 全折结果，不要只看单折。
3. 当前项目建议新增“早停（监控 val macro F1）”，因为多个策略都出现早期达到最优、后期过拟合。
