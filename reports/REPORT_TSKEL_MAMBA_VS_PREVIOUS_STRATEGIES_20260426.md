# TSkel-Mamba 训练结果复盘与历史策略对比（2026-04-26）

## 1. 分析目标与范围


1. 在保持同一数据加载方法的前提下，不同模型（TSkel-Mamba vs 历史 ST-GCN/TCN）差异如何。
2. 在保持同一模型（TSkel-Mamba）的前提下，不同数据划分策略差异如何。
3. 模型架构理论优势是否在当前数据上转化为实际改进。

本次新增重跑实验目录：
- `runs/skeleton_action_tskel_mamba_rerun_20260426_group_random_40ep`
- `runs/skeleton_action_tskel_mamba_rerun_20260426_stratified_40ep`
- `runs/skeleton_action_tskel_mamba_rerun_20260426_fixed_videos_40ep`
- `runs/skeleton_action_tskel_mamba_rerun_20260426_group_kfold_40ep`

历史主要对照目录（40 epoch）：
- `runs/2/skeleton_action_stgcn_*_40ep`
- 对应汇总文档：`reports/2/REPORT_STGCN_40EP_SPLIT_COMPARISON.md`

说明：当前仓库中没有完整的 TCN 40 epoch 多策略结果（仅 smoke 或模型清单），因此“模型级实测对比”主要以 ST-GCN 为强对照，TCN 仅做方法论位点说明，不做同级数值结论。

---

## 2. 对齐前提：同一数据加载方法

### 2.1 已对齐项（可直接横向比较）

本次 TSkel-Mamba 与历史 ST-GCN 使用同一训练入口与同一数据管道：

- 训练入口：`scripts/train/train_skeleton_action_classifier.py`
- 数据加载：`ppq_tcn_dataset/data_loaders/skeleton_action_dataset.py`
- 输入张量：`[B, T, J, C]`，其中 `J=18`、`C=3(x_rel, y_rel, conf)`
- 预处理：root-relative + scale-normalized + conf threshold + seq_len 截断/补零
- split 机制：`fixed_videos/random/stratified/group_random/group_kfold`
- 优化基本配置：40 epoch、batch=32、lr=1e-3、wd=1e-4、seed=42、AMP on

因此，本报告中的模型差异主要可归因于“模型架构本身 + 其训练动态”，而不是数据读取口径差异。

### 2.2 风险提示

- 数据集中存在个别缺失骨架文件（如 041_0009），本次已做容错处理为“空序列样本”，避免训练崩溃。
- `group_random` 与 `group_kfold(fold0)` 在当前 seed 下结果一致，说明该折分组与随机分组高度重合；这会限制“kfold 单折”的代表性。

---

## 3. 模型架构差异：TSkel-Mamba vs ST-GCN/TCN

### 3.1 TSkel-Mamba（本次接入）

实现位置：`src/action_models.py` 中 `TSkelMambaClassifier`。

核心结构：
1. 帧级投影：`Linear(J*C -> d_model)`。
2. 时序编码：叠加位置嵌入后，经过多层 Mamba-style temporal block。
3. 每层 block：LayerNorm + 线性扩展 + depthwise 1D temporal conv + 门控融合（SiLU * sigmoid）+ 残差。
4. 时序池化（支持 mask）后分类头输出。

直观理解：
- 它在时间维上做“轻量状态空间/门控卷积混合”建模，参数效率高于全注意力，长序列建模比纯 TCN 更灵活。

### 3.2 ST-GCN（历史对照）

- 先做图卷积（基于人体拓扑邻接）再做时间卷积。
- 强项在于显式利用关节连接先验；弱项在于跨视频域偏移时，固定图先验与时序表达可能不够鲁棒。

### 3.3 TCN（历史基线位点）

- 以膨胀时序卷积为主，结构简单稳定、训练快。
- 对局部时序模式有效，但对复杂长程依赖与跨域变化的表达能力通常弱于更先进时序结构。

### 3.4 理论优势（TSkel-Mamba）

1. 对长序列依赖更友好：通过状态混合与门控机制，能在较低复杂度下保留长程信息。
2. 时间建模更细粒度：相比固定膨胀卷积，门控有机会做更自适应的时间选择。
3. 与现有骨架输入兼容：不要求改数据格式，迁移成本低。

理论不足与风险：
1. 对小数据和分布偏移容易“学太快”，早期达到最优后过拟合显著。
2. 若缺少早停/正则化，后期验证指标会明显回落（本次实测已出现）。

---

## 4. 实测结果：同一模型，不同数据策略（TSkel-Mamba）

### 4.1 40 Epoch 结果汇总（本次重跑）

| 策略 | best epoch | best val acc | best val macro F1 | final val macro F1 |
|---|---:|---:|---:|---:|
| group_random | 9 | 0.3905 | 0.3873 | 0.2929 |
| group_kfold (fold0) | 9 | 0.3905 | 0.3873 | 0.2929 |
| fixed_videos (least-sample plan) | 8 | 0.8205 | 0.7756 | 0.5769 |
| stratified | 17 | 0.9517 | 0.9522 | 0.9465 |

### 4.2 现象与结论

1. stratified 表现最强（best F1=0.9522），且 final 保持高位，说明同分布下模型容量足够。
2. group_random/group_kfold(fold0) 明显偏低（best F1=0.3873），跨视频泛化仍是主要瓶颈。
3. fixed_videos 本次结果显著高于历史 ST-GCN（见下一节），但在第 8 轮后同样存在过拟合回落。
4. 早停需求强：多策略都表现出“best epoch 较早 + 后期下降”的特征，尤其 group_random/fixed_videos。

---

## 5. 实测结果：同一数据策略，不同模型（TSkel-Mamba vs ST-GCN）

历史 ST-GCN 对照取自 `runs/2` 与 `reports/2/REPORT_STGCN_40EP_SPLIT_COMPARISON.md`。

| 策略 | ST-GCN best F1 | TSkel-Mamba best F1 | 差值 (Mamba-STGCN) |
|---|---:|---:|---:|
| fixed_videos | 0.3333 | 0.7756 | +0.4423 |
| group_random | 0.4572 | 0.3873 | -0.0699 |
| group_kfold(fold0) | 0.4572 | 0.3873 | -0.0699 |
| stratified | 0.9668 | 0.9522 | -0.0146 |

### 5.1 结论（是否“实际改进”）

1. **有改进的场景**：fixed_videos 压力测试下，TSkel-Mamba 明显优于 ST-GCN（+0.4423 macro F1）。
2. **无改进/退步场景**：group_random/group_kfold(fold0) 下，TSkel-Mamba 低于 ST-GCN（约 -0.07）。
3. **接近但未超越场景**：stratified 下 TSkel-Mamba 接近 ST-GCN，但仍略低。

因此，不能得出“TSkel-Mamba 全面优于历史方案”的结论；更准确是：
- 在某些高压力固定划分上有显著收益；
- 在跨视频分组泛化上仍需优化；
- 在同分布策略上已接近强基线，但尚未稳定超越。

---

## 6. 关键分析维度回答

### 6.1 同一个数据集载入方法，模型不同的差异

在相同 loader 和 split 下，性能差异来自模型时序建模偏好：

1. TSkel-Mamba 在固定划分（least-sample val plan）上更能利用时序动态信号，显著提升 macro F1。
2. ST-GCN 在 group_random/fold0 上更稳，可能受益于人体拓扑先验对跨视频噪声的约束。
3. TSkel-Mamba 的训练动态更“陡峭”：训练集很快接近 1.0，验证集若无早停会快速回落。

### 6.2 同一个模型，数据集载入方法不同的差异（以 TSkel-Mamba 为例）

1. stratified/random 类策略：指标高，反映“同分布泛化能力”。
2. group_random/group_kfold：指标大幅下降，反映“跨视频域偏移”问题。
3. fixed_videos（least-sample）：可作为高压测试，能暴露类别薄弱与过拟合速度。

结论：对 TSkel-Mamba，数据划分策略带来的影响远大于小幅模型超参变化，策略选择直接决定性能区间。

---

## 7. 对后续整改的可执行建议

### 7.1 训练策略

1. 增加早停（监控 val macro F1，patience=5~8），避免后期过拟合拖低 final 表现。
2. 在 group_random/group_kfold 上优先调正则：提高 dropout、增加 label smoothing、适度减小 d_model 或层数。
3. 采用两阶段评估：先 stratified 快速筛选模型，再 group_kfold 全折确认泛化。

### 7.2 数据与划分

1. 补跑 group_kfold 全 5 折并汇总均值/方差，不再只看 fold0。
2. 固定维护一份“可比实验矩阵”（同数据、同超参预算、同 epoch 上限）。
3. 对缺失骨架样本单独统计比例，避免隐性噪声影响模型对比结论。

### 7.3 模型层面

1. 在 TSkel-Mamba 上加入更强时序正则（stochastic depth / temporal dropout）和 warmup。
2. 试验较小容量版本（例如 d_model=192, layers=4）对 group_random 泛化可能更有利。
3. 若目标是跨视频稳健性，可尝试融合轻量图先验（Mamba + graph bias）而不是纯时序堆叠。

---

## 8. 最终结论

1. 本次“重新执行”后，TSkel-Mamba 已在你的原训练框架中稳定运行，并完成多策略 40 epoch 对照。
2. 其理论优势在 fixed_videos 压测场景被验证为“显著改进”。
3. 但在你最关心的跨视频分组泛化（group_random/group_kfold fold0）上，当前版本尚未超过历史 ST-GCN。
4. 现阶段最合理结论是：TSkel-Mamba 是有潜力的新主力候选，但还需要针对跨视频泛化进行定向优化，不能直接替代所有旧基线。

---

## 9. 证据文件索引

- 新实验：
  - `runs/skeleton_action_tskel_mamba_rerun_20260426_group_random_40ep/history.json`
  - `runs/skeleton_action_tskel_mamba_rerun_20260426_stratified_40ep/history.json`
  - `runs/skeleton_action_tskel_mamba_rerun_20260426_fixed_videos_40ep/history.json`
  - `runs/skeleton_action_tskel_mamba_rerun_20260426_group_kfold_40ep/history.json`
  - `runs/skeleton_action_tskel_mamba_rerun_20260426_multistrategy_manifest.json`

- 历史对照：
  - `reports/2/REPORT_STGCN_40EP_SPLIT_COMPARISON.md`
  - `runs/2/skeleton_action_stgcn_*_40ep/history.json`

- 训练与模型代码：
  - `scripts/train/train_skeleton_action_classifier.py`
  - `src/action_models.py`
  - `ppq_tcn_dataset/data_loaders/skeleton_action_dataset.py`
