# Paper Revision Notes After Upper-Body Experiments - 2026-06-13

## 新论文定位

建议把论文定位从“提出一个一定优于所有 baseline 的 TT-PAMamba 模型”调整为：

> A quality-controlled upper-body skeleton benchmark and empirical study for fine-grained table tennis stroke recognition.

也就是：数据协议、QC、hit-window、上半身过滤和强 baseline 是论文的硬贡献；TT-PAMamba 作为面向乒乓球相位建模的探索性模型，其中 part-level scan 有潜力，但当前 full v2 不应被包装成最终优胜模型。

## 推荐标题

中文：

```text
面向细粒度乒乓球击球识别的质量控制上半身骨架基准与时序建模研究
```

英文：

```text
Quality-Controlled Upper-Body Skeleton Benchmarking for Fine-Grained Table Tennis Stroke Recognition
```

如果仍想保留 TT-PAMamba：

```text
Quality-Controlled Upper-Body Skeleton Benchmarking and Phase-Aware Temporal Modeling for Fine-Grained Table Tennis Stroke Recognition
```

## 摘要应改成这样

不要再说 TT-PAMamba 是整体最优。建议摘要核心逻辑：

1. 乒乓球动作差异集中在击球瞬间和上肢轨迹。
2. 原始 2D OpenPose 下半身关节在乒乓球视频中极不稳定，会干扰细粒度分类。
3. 本文构建人工 QC hit-window 数据集，并系统比较 full-body 与 upper-body 骨架。
4. 实验显示 upper-body 600ms/T40 + TCN 达到最佳单 split Macro-F1 0.6807，并在 3-fold 中达到 mean Macro-F1 0.6835。
5. 消融显示 part-level scan 对 TT-PAMamba-v2 有帮助，但 full v2 仍不稳定。
6. 结论：可靠骨架选择和评估协议比盲目堆叠复杂结构更关键。

可直接使用的英文摘要草稿：

```text
Fine-grained table tennis stroke recognition from monocular 2D skeletons is challenging because discriminative cues are short, subtle, and concentrated around the hitting moment. In real table tennis videos, automatically extracted full-body poses are often noisy, especially for lower-body joints that are frequently occluded, truncated, or weakly correlated with stroke identity. This paper presents a quality-controlled hit-window skeleton benchmark and systematically studies the effect of upper-body skeleton filtering for table tennis action recognition. Starting from manually corrected hit-centered skeleton windows, we derive 600ms/T40, 800ms/T48, and T64 temporal-resolution variants under video-level evaluation protocols. Experiments show that removing unreliable lower-body joints substantially improves recognition: an upper-body 600ms/T40 TCN achieves 68.80% accuracy and 68.07% Macro-F1 on the fixed split, outperforming the best full-body setting by 2.95 Macro-F1 points. Under 3-fold video-level validation, the same upper-body setting reaches 68.35% mean Macro-F1. We further analyze phase-aware and part-level temporal modeling through TT-PAMamba variants. The results indicate that part-level temporal scanning is beneficial, whereas overly complex graph and phase injections may be unstable under noisy 2D poses. These findings highlight that reliable skeleton selection and strict quality control are essential for fine-grained sports action recognition.
```

## 贡献点重写

推荐贡献点：

1. 构建经过人工 QC 的乒乓球 hit-window 2D 骨架数据集，删除错误动作、错误视频，并保留人工修复的目标人重建结果。
2. 提出上半身骨架过滤协议，证明去掉不可靠下半身关节可显著提升细粒度击球识别。
3. 系统比较 600ms/T40、800ms/T48 和 T64 temporal-resolution control，发现 upper-body 600ms/T40 是当前最强设置。
4. 在固定视频验证和 3-fold video-level split 下评估 TCN、ST-GCN、MST-GCN、TSkel-Mamba、TT-PAMamba。
5. 通过 TT-PAMamba-v2 消融揭示 part-level temporal scan 的有效性，以及复杂图/相位模块在 noisy 2D pose 下的风险。

## 结果表应该这样组织

### Table 1: Full-body vs Upper-body Main Results

| Skeleton | Window | Model | Accuracy | Macro-F1 |
|---|---|---|---:|---:|
| full-body | 600ms/T40 | TCN | 0.6033 | 0.5856 |
| full-body | 800ms/T48 | TCN | 0.6756 | 0.6512 |
| upper-body | 600ms/T40 | TCN | 0.6880 | 0.6807 |
| upper-body | 800ms/T48 | TCN | 0.6198 | 0.5997 |

重点强调：最佳结果从 full-body 800ms/T48 转移到 upper-body 600ms/T40。

### Table 2: Upper-body 600ms/T40 Model Comparison

| Model | Accuracy | Macro-F1 |
|---|---:|---:|
| TCN | 0.6880 | 0.6807 |
| TSkel-Mamba | 0.6054 | 0.5891 |
| ST-GCN | 0.5517 | 0.5408 |
| TT-PAMamba-v1 | 0.5744 | 0.5248 |
| MST-GCN | 0.4773 | 0.4726 |
| TT-PAMamba-v2 | 0.4194 | 0.3746 |

### Table 3: Upper-body 600ms/T40 K-Fold

| Model | Mean Acc | Mean Macro-F1 | Std Macro-F1 |
|---|---:|---:|---:|
| TCN | 0.7205 | 0.6835 | 0.0828 |
| TT-PAMamba-v1 | 0.7127 | 0.6528 | 0.0417 |
| MST-GCN | 0.7025 | 0.6521 | 0.0649 |
| TT-PAMamba-v2 | 0.6308 | 0.5800 | 0.0101 |

### Table 4: TT-PAMamba-v2 Ablation

| Variant | Macro-F1 |
|---|---:|
| baseline | 0.5464 |
| + smooth kinematic residual | 0.5386 |
| + graph residual gate | 0.5283 |
| + phase prior | 0.4298 |
| + part scan | 0.5819 |
| full v2 | 0.3746 |

这张表要诚实写成“诊断性消融”，不是成功消融。亮点是 part scan。

## 讨论部分要强调的点

### 1. 为什么上半身有效

乒乓球击球类别主要由手腕、肘、肩、颈部姿态和击球相位决定。OpenPose 在乒乓球视频中经常无法稳定估计膝盖、脚踝等下半身点；这些点既不稳定，又不总是与击球类型强相关。保留它们会让模型学习到场景噪声、站位偏差和遮挡伪特征。

### 2. 为什么 600ms/T40 变强

full-body 时，800ms/T48 曾经更强，可能因为长窗口提供了更多上下文来抵消噪声。上半身过滤后，骨架更干净，600ms/T40 更聚焦击球相位，减少随挥、相邻击球和非判别动作。

### 3. 为什么 TT-PAMamba 没有成为最佳

当前数据规模较小，2D pose 有噪声，复杂模块容易过拟合或放大错误运动学。特别是 graph 和 phase injection 如果设计过强，可能压过原始时序信号。相比之下，TCN 的局部时序卷积更稳定。

### 4. TT-PAMamba 还能怎么救

下一版不要堆模块，应改成 TT-PAMamba-light：

- upper-body only,
- part scan 保留，
- phase module 改成轻量 temporal attention/weighting，
- graph injection 只做弱正则或不用，
- 加强 topspin 类的轨迹判别。

## 下一步实验建议

优先级从高到低：

1. 跑 `upper_clean`：去掉左右髋，只保留头颈双臂，验证髋点是否仍有噪声。
2. 跑 `arms_only`：只保留颈肩肘腕，验证动作是否几乎完全由上肢决定。
3. 设计并训练 `TT-PAMamba-light`，只保留 part scan + 轻量 phase weighting。
4. 为 `forehand-topspin` / `backhand-topspin` 做混淆样本可视化。
5. 暂停 full v2 复杂组合，不再投入大预算，除非先做结构简化。
