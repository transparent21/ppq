# MST-GCN vs TSkel-Mamba 多维度对比报告（2026-05-06）

## 1. 目标与范围

- 目标：基于现有单模态骨架数据，对比 MST-GCN 与 TSkel-Mamba 在多种划分策略下的表现，并给出多维度分析。
- 数据集：当前仓库的骨架动作数据集（`ppq_tcn_dataset/annotations/dataset.json`）。
- 约束：无“人-球台相对位置”模态，MST-GCN 采用单模态实现。

## 2. 对齐与差异

### 2.1 已对齐项

- 训练入口：`scripts/train/train_skeleton_action_classifier.py`
- 数据加载：`ppq_tcn_dataset/data_loaders/skeleton_action_dataset.py`
- 输入张量：`[B, T, J, C]`，`J=18`，`C=3(x_rel, y_rel, conf)`
- 划分策略：`fixed_videos / random / stratified / group_random / group_kfold`

### 2.2 关键差异（影响对比）

- 模态：MST-GCN 为单模态；TSkel-Mamba 仍为单模态（与本仓库一致）。
- 训练轮次：MST-GCN 60 epoch；TSkel-Mamba 40 epoch。
- 优化器：MST-GCN 使用 SGD（momentum=0.9）；TSkel-Mamba 历史记录为 AdamW 默认（报告中 AMP on）。
- 下采样与序列长度：MST-GCN 使用 seq_len=128；TSkel-Mamba 报告为 seq_len=48。

因此，本报告更多对比“趋势与相对表现”，而非严格同配置的数值对比。

## 3. 结果对比（Best val macro F1）

| 策略 | MST-GCN (60ep) | TSkel-Mamba (40ep) | 备注 |
|---|---:|---:|---|
| fixed_videos | 0.4964 | 0.7756 | TSkel-Mamba 显著更高 |
| random | 0.8986 | 未提供 | TSkel-Mamba 报告未含 random |
| stratified | 0.9020 | 0.9522 | TSkel-Mamba 略高 |
| group_random | 0.4477 | 0.3873 | MST-GCN 略高 |
| group_kfold (fold0) | 0.4477 | 0.3873 | MST-GCN 略高 |
| group_kfold (5折均值) | 0.3965 | 未提供 | MST-GCN fold2 有 NaN 风险 |

说明：
- MST-GCN group_kfold 5折均值 = (0.4477+0.4476+0.3980+0.3648+0.3245) / 5 = 0.3965。

## 4. 维度对比分析

### 4.1 同分布能力（random / stratified）

- MST-GCN 在 random/stratified 上达到 0.8986 / 0.9020。
- TSkel-Mamba 在 stratified 上达到 0.9522，显著高于 MST-GCN。
- 结论：TSkel-Mamba 在同分布场景更强，表明其时序建模能力更适合稳定同分布泛化。

### 4.2 跨视频泛化（group_random / group_kfold）

- MST-GCN 在 group_random / fold0 上略高（0.4477 vs 0.3873）。
- TSkel-Mamba 在跨视频场景下降明显，与历史 ST-GCN 类似。
- 结论：MST-GCN 在跨视频泛化上略优，但整体仍偏低，跨域偏移仍是瓶颈。

### 4.3 固定划分压力测试（fixed_videos）

- TSkel-Mamba 固定划分表现明显优于 MST-GCN（0.7756 vs 0.4964）。
- 说明 Mamba 的时序建模在固定划分中更易利用时序细节。

### 4.4 训练稳定性与异常

- MST-GCN 的 group_kfold fold2 出现 `val loss = nan`，提示该 fold 可能存在异常数据分布或缺失样本。
- TSkel-Mamba 报告中无类似 NaN 记录。

## 5. 关键结论

1. **同分布场景**：TSkel-Mamba 优于 MST-GCN（stratified）。
2. **跨视频泛化**：MST-GCN 略优，但整体仍较低。
3. **固定划分压力测试**：TSkel-Mamba 明显更强。
4. **训练稳定性**：MST-GCN group_kfold fold2 存在 NaN，需要排查。

## 6. 已实现 / 未实现

**已实现：**
- MST-GCN 单模态模型复现（自适应 GCN + MS-TCN）。
- 多策略训练与完整输出。

**未实现 / 不可比：**
- MST-GCN 双模态输入（人-球台相对位置）。
- P2A 数据集与论文硬件对齐。
- 与 TSkel-Mamba 的完全同配置对比（epoch、seq_len、优化器不一致）。

## 7. 证据文件索引

- MST-GCN 报告：`reports/REPORT_MSTGCN_REPRO_20260505.md`
- TSkel-Mamba 报告：`reports/REPORT_TSKEL_MAMBA_VS_PREVIOUS_STRATEGIES_20260426.md`
- MST-GCN 训练输出：`runs/skeleton_action_mstgcn_*`
- TSkel-Mamba 训练输出：`runs/skeleton_action_tskel_mamba_rerun_20260426_*`
