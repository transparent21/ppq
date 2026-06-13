# TT-PAMamba Hit-Window Experiments: Results and Next-Step Analysis

生成时间：2026-06-05
项目目录：`D:\work\ppq`
主要汇总文件：`ppq_hit_window_lab/artifacts/experiment_reports/experiment_summary.json`
表格来源：`ppq_hit_window_lab/artifacts/experiment_reports/paper_tables.md`

> 说明：本文档只分析已经完整跑完并汇总的 23 个 run。`hit_window_suite_20260605_fair_fixed_val` 正在进行 fixed validation 对照，尚未纳入结论。

## 1. 当前实验完成情况

| 实验组 | 完成 run 数 | 说明 |
|---|---:|---|
| Main results | 7 | 主结果表，包括 legacy、TCN/ST-GCN/MST-GCN/TSkel-Mamba/TT-PAMamba |
| TT-PAMamba ablation | 6 | TT-PAMamba 模块开关消融 |
| Data strategy | 4 | legacy、600ms/T40、800ms/T48、1000ms/T64 |
| 3-fold stability | 6 | MST-GCN 与 TT-PAMamba 各 3 折 |
| Fair fixed-val | 进行中 | 固定 `hit800 clean` 验证视频的公平窗口对照 |

旧失败目录中有 9 个 `failed_before_epoch`，来自早期 `--resume_auto` bug，均为 0 epoch，不参与结果分析。

## 2. 数据集与窗口统计

| 数据版本 | 样本数 | 视频数 | T | 说明 |
|---|---:|---:|---:|---|
| legacy_10f | 2957 | 104 | 48 padding/interp | 原始短窗口数据，训练时统一到 `seq_len=48` |
| hit600ms_t40 clean | 2878 | 103 | 40 | 击球前后各 300ms |
| hit800ms_t48 clean | 2863 | 103 | 48 | 击球前后各 400ms，原计划主数据集 |
| hit1000ms_t64 clean | 2840 | 103 | 64 | 击球前后各 500ms |
| hit800ms_t48 full | 2957 | 104 | 48 | 保留所有可生成样本，含质量标记样本 |

重要提醒：当前 `data strategy` 表使用 `stratified_group` 自动划分。不同数据版本因 clean 过滤后样本集合不同，自动选出的验证视频也不同。因此 `data strategy` 当前结果不能直接作为“窗口长度优劣”的最终证据。已经启动 fixed-val 对照来解决这个问题。

## 3. 主结果表

| 数据版本 | 模型 | Split | Best Epoch | Accuracy | Macro-F1 |
|---|---|---|---:|---:|---:|
| legacy_10f | MST-GCN | stratified_group | 30 | 0.6691 | 0.6741 |
| hit800ms_t48 clean | TCN | stratified_group | 12 | 0.6030 | 0.6187 |
| hit800ms_t48 clean | ST-GCN | stratified_group | 10 | 0.5337 | 0.5346 |
| hit800ms_t48 clean | MST-GCN | stratified_group | 28 | 0.5506 | 0.5511 |
| hit800ms_t48 clean | TSkel-Mamba | stratified_group | 5 | 0.5150 | 0.5295 |
| hit800ms_t48 clean | TT-PAMamba | stratified_group | 11 | 0.5375 | 0.5526 |
| hit800ms_t48 full | TT-PAMamba | stratified_group | 17 | 0.6130 | 0.6300 |

### 主结果观察

1. 在当前单 split 上，`legacy_10f + MST-GCN` 最高，Macro-F1 为 `0.6741`。这与原先预期“800ms/T48 应明显优于 legacy”不一致。
2. 在 `hit800ms_t48 clean` 上，最强 baseline 是 TCN，Macro-F1 为 `0.6187`，明显高于 MST-GCN 和 TT-PAMamba。
3. `TT-PAMamba hit800 clean` 与 `MST-GCN hit800 clean` 几乎持平：`0.5526` vs `0.5511`。单 split 下不能声称 TT-PAMamba 明显优于 MST-GCN。
4. `hit800 full + TT-PAMamba` 达到 `0.6300`，显著高于 clean 版 `0.5526`。这说明被 clean 过滤掉的样本并不一定全是坏样本，或者 clean/ full 的验证集难度不同。
5. 多数模型 best epoch 较早，例如 TCN epoch 12、TT-PAMamba epoch 11、TSkel-Mamba epoch 5，说明 60 epoch 训练可能存在后期过拟合，后续应考虑早停或报告 best checkpoint。

## 4. TT-PAMamba 消融结果

| 版本 | Kinematic | Dominant Graph | Phase MTI | Part Mamba | Frequency | Fusion | Macro-F1 |
|---|---:|---:|---:|---:|---:|---|---:|
| baseline | 否 | 否 | 否 | 否 | 否 | concat | 0.5524 |
| + kinematic | 是 | 否 | 否 | 否 | 否 | concat | 0.4879 |
| + dominant graph | 是 | 是 | 否 | 否 | 否 | concat | 0.4802 |
| + phase MTI | 是 | 是 | 是 | 否 | 否 | concat | 0.5079 |
| + part-level scan | 是 | 是 | 是 | 是 | 否 | concat | 0.5366 |
| full TT-PAMamba | 是 | 是 | 是 | 是 | 是 | gated | 0.5526 |

### 消融结论

当前消融结果不支持“每个领域模块都有稳定正贡献”的说法：

1. `baseline` 与 `full TT-PAMamba` 几乎相同：`0.5524` vs `0.5526`。
2. `kinematic` 单独加入后从 `0.5524` 降到 `0.4879`，说明速度、加速度、骨向量等特征当前可能放大了 2D pose 抖动。
3. `dominant graph` 进一步降到 `0.4802`，说明当前 dominant arm 估计或动力链图注入过强，可能把错误侧手臂或噪声连接强化了。
4. `phase MTI` 恢复到 `0.5079`，但仍低于 baseline，说明相位估计有一定帮助但不足以抵消前面模块噪声。
5. `part-level scan` 到 `0.5366`，接近 baseline，但仍没有超过。
6. `frequency + gated fusion` 将 full 拉回 `0.5526`，说明 gated/frequency 有补偿作用，但不是明显提升。

因此，论文目前不应写成“消融逐步提升”。更诚实也更有价值的说法是：当前 TT-PAMamba 的领域模块需要更稳健的门控、平滑与弱注入策略。

## 5. 数据策略结果

| 数据窗口 | T | 模型 | Best Epoch | Accuracy | Macro-F1 |
|---|---:|---|---:|---:|---:|
| legacy fixed 10/11 frames | 48 | TT-PAMamba | 5 | 0.6691 | 0.6549 |
| 600ms | 40 | TT-PAMamba | 29 | 0.6063 | 0.6219 |
| 800ms | 48 | TT-PAMamba | 11 | 0.5375 | 0.5526 |
| 1000ms | 64 | TT-PAMamba | 2 | 0.6515 | 0.6599 |

### 数据策略观察

1. 当前自动 split 下，`1000ms/T64` 最好，Macro-F1 为 `0.6599`。
2. `600ms/T40` 次之，Macro-F1 为 `0.6219`。
3. `800ms/T48` 最差，Macro-F1 为 `0.5526`。
4. legacy TT-PAMamba 达到 `0.6549`，接近 1000ms/T64。

但这些结果存在验证集差异：

| 数据版本 | Val Samples | 验证视频选择方式 |
|---|---:|---|
| legacy_10f | 553 | 自动 stratified_group |
| hit600ms_t40 | 未在当前表中展开 | 自动 stratified_group |
| hit800ms_t48 clean | 534 | 自动 stratified_group |
| hit1000ms_t64 clean | 528 | 自动 stratified_group |
| hit800ms_t48 full | 553 | 自动 stratified_group |

其中 `hit800 clean` 与 `hit1000 clean` 的验证视频集合不同。因此，1000ms 高分可能来自窗口更合理，也可能来自验证集更容易。fixed-val 对照正在补这个缺口。

## 6. 3-Fold 稳定性结果

| 模型 | Fold 0 Macro-F1 | Fold 1 Macro-F1 | Fold 2 Macro-F1 | Mean Macro-F1 | Std |
|---|---:|---:|---:|---:|---:|
| MST-GCN | 0.6955 | 0.6573 | 0.6566 | 0.6698 | 0.0182 |
| TT-PAMamba | 0.7099 | 0.6676 | 0.6589 | 0.6788 | 0.0223 |

| 模型 | Mean Accuracy | Accuracy Std |
|---|---:|---:|
| MST-GCN | 0.6816 | 0.0116 |
| TT-PAMamba | 0.6830 | 0.0078 |

### KFold 观察

1. 在 3-fold 上，TT-PAMamba 平均 Macro-F1 比 MST-GCN 高约 `0.0090`。
2. 差距很小，且 TT-PAMamba 标准差更大：`0.0223` vs `0.0182`。
3. 这说明 TT-PAMamba 有潜力，但优势尚不足以支撑强结论。
4. 如果写论文，应表述为：“TT-PAMamba 在 3-fold video-level 评估中略高于 MST-GCN，但仍需进一步稳定模块设计。”

## 7. 每类表现分析

### hit800 clean：TCN / MST-GCN / TT-PAMamba 对比

| 类别 | TCN Recall | MST-GCN Recall | TT-PAMamba Recall | 主要问题 |
|---|---:|---:|---:|---|
| backhand-block | 0.735 | 0.518 | 0.627 | TT-PAMamba 介于 TCN 和 MST-GCN 之间 |
| backhand-flick | 0.827 | 0.587 | 0.573 | TCN 明显最好 |
| backhand-topspin | 0.228 | 0.278 | 0.228 | 三者都弱，是核心困难类 |
| forehand-drive | 1.000 | 0.933 | 1.000 | 过于容易，可能验证视频特征明显 |
| forehand-flick | 0.372 | 0.209 | 0.221 | 三者都弱，是核心困难类 |
| forehand-lob | 0.771 | 0.747 | 0.855 | TT-PAMamba 最好 |
| forehand-topspin | 0.482 | 0.759 | 0.470 | MST-GCN 最好 |

核心混淆集中在：

1. `backhand-topspin`
2. `forehand-flick`
3. 部分 `forehand-topspin`

这些类别很可能共享相似准备姿态或随挥，判别点集中在击球附近的细微速度方向和手臂路径。当前 TT-PAMamba 的速度/相位模块没有稳定解决这些类，反而可能引入噪声。

### 1000ms/T64 TT-PAMamba 的类表现

| 类别 | Recall | F1 |
|---|---:|---:|
| backhand-block | 0.646 | 0.498 |
| backhand-flick | 0.387 | 0.518 |
| backhand-topspin | 0.333 | 0.464 |
| forehand-drive | 0.911 | 0.953 |
| forehand-flick | 0.619 | 0.623 |
| forehand-lob | 0.843 | 0.791 |
| forehand-topspin | 0.901 | 0.772 |

相较 800ms/T48，1000ms/T64 对 `forehand-flick`、`forehand-topspin`、`backhand-topspin` 有明显改善。这支持一个假设：800ms 窗口可能截掉了部分引拍/随挥信息；1000ms 提供了更完整的动作上下文。

但由于验证视频不同，该结论必须等待 fixed-val 对照确认。

## 8. 当前最重要的风险

### 风险 1：单 split 与 kfold 结论不一致

单 split 上，`hit800 clean` 的 MST-GCN/TT-PAMamba 都只有约 `0.55` Macro-F1；但 3-fold 平均约 `0.67-0.68`。这说明当前单 split 验证集可能偏难，或者 fold 划分差异很大。

论文中不能只报告单 split，也不能只挑高分 fold。更合理的是：

1. 主表报告 3-fold mean ± std。
2. 单 split 作为可复现实验设置附表。
3. 对 fixed-val 结果做窗口策略对照。

### 风险 2：clean 过滤不一定提升模型

`hit800 full + TT-PAMamba` 高于 `hit800 clean + TT-PAMamba`。这可能说明：

1. clean 排除规则过严，删掉了有用样本。
2. full 和 clean 的验证视频不同，不能直接比较。
3. `weak_anchor`、`interpolated_heavy` 等质量标记未必都等价于坏样本。

后续应考虑质量标记作为 sample weight 或辅助特征，而不是简单排除。

### 风险 3：TT-PAMamba 模块贡献不成立

消融显示领域模块没有带来稳定提升。当前模型可以作为探索性方法，但若要写成强方法，需要修改模块设计。

## 9. 我建议下一步做什么

### 第一步：等待 fixed-val 对照完成

当前正在运行：

```text
suite: hit_window_suite_20260605_fair_fixed_val
pid: 24132
当前阶段: fair_hit800_t48_mstgcn_hit800val 正在训练
```

查看进度：

```powershell
Get-Content ppq_hit_window_lab/artifacts/logs/hit_window_suite_20260605_fair_fixed_val.stdout.log -Tail 80
Get-Content ppq_hit_window_lab/artifacts/logs/hit_window_suite_20260605_fair_fixed_val.stderr.log -Tail 80
```

fair suite 跑完后重新汇总：

```powershell
D:\opt\module\software\anaconda\envs\openmmlab\python.exe scripts/train/summarize_hit_window_experiments.py --runs_root runs --pattern "hit_window_suite_*" --include_existing runs/mstgcn_hit800ms_t48_stratified_group --output_dir ppq_hit_window_lab/artifacts/experiment_reports
```

### 第二步：如果 fixed-val 仍支持 1000ms/T64，改主数据窗口

如果 `fair_hit1000_t64_tt_pamamba_hit800val` 仍显著高于 `fair_hit800_t48_tt_pamamba_hit800val`，建议论文主数据策略从 `800ms/T48` 改为 `1000ms/T64`，并将 `800ms/T48` 作为对照。

可能的新表述：

> We initially used an 800 ms hit-centered window, but fixed-validation comparison shows that extending the temporal context to 1000 ms improves recognition, likely because it preserves more backswing and follow-through cues.

### 第三步：改 TT-PAMamba 模块，不要继续盲目加训练

建议的模型改动：

1. 对输入坐标先做 temporal smoothing，再计算 velocity/acceleration。
2. kinematic features 不直接替换输入投影，而是用小权重残差注入：`x = base + gamma * kin`，`gamma` 初始化为 `0.1` 或可学习。
3. dominant graph 不直接叠加强图，而是改成 gated residual：`x = x + gate * graph(x)`，gate 初始化偏小。
4. phase MTI 不直接 softmax 全局定位，可加入 hit-center prior，使相位注意力默认靠近窗口中心。
5. frequency branch 加 LayerNorm，并以 gated residual 融合，而不是拼接后强行分类。

### 第四步：论文写法暂时保持谨慎

在 fixed-val 出来前，论文不应写：

- “800ms/T48 优于 legacy”
- “TT-PAMamba 显著优于 MST-GCN”
- “每个模块逐步提升”

可以先写：

- “video-level split is necessary”
- “3-fold evaluation shows TT-PAMamba is competitive with MST-GCN”
- “longer real-time windows may preserve useful follow-through cues”
- “current phase/dominant-arm modules need robust gating due to noisy 2D skeletons”

## 10. 可直接填入论文的当前数字

### 主结果候选

| 模型/数据 | Accuracy | Macro-F1 |
|---|---:|---:|
| legacy_10f + MST-GCN | 0.6691 | 0.6741 |
| hit800 clean + TCN | 0.6030 | 0.6187 |
| hit800 clean + MST-GCN | 0.5506 | 0.5511 |
| hit800 clean + TT-PAMamba | 0.5375 | 0.5526 |
| hit800 full + TT-PAMamba | 0.6130 | 0.6300 |

### KFold 候选

| 模型 | Accuracy Mean | Accuracy Std | Macro-F1 Mean | Macro-F1 Std |
|---|---:|---:|---:|---:|
| MST-GCN | 0.6816 | 0.0116 | 0.6698 | 0.0182 |
| TT-PAMamba | 0.6830 | 0.0078 | 0.6788 | 0.0223 |

### 消融候选

| 版本 | Macro-F1 |
|---|---:|
| baseline | 0.5524 |
| + kinematic | 0.4879 |
| + dominant graph | 0.4802 |
| + phase MTI | 0.5079 |
| + part-level scan | 0.5366 |
| full TT-PAMamba | 0.5526 |

这些数字可以放入实验记录，但论文正文需要等 fixed-val 和可能的模型修订后再最终落表。
