# QC-600 Focus 实验结果分析

日期：2026-06-09
结果目录：`ppq_hit_window_lab/artifacts/qc_600_focus_reports`
训练目录：`runs/qc_600_focus_suite_20260607`

## 1. 当前完成情况

本轮 `qc_600_focus` 套件已经完整跑完，共 29 个正式 run，全部记录到 60 epoch，且每个 run 都有 `best.pt`、`history.json`、`best_confusion_matrix.csv` 和 `dataset_meta.json`。汇总文件已经生成：

- `experiment_summary.json`
- `paper_tables.md`
- `per_class_recall.csv`

使用的基础数据集为：

```text
ppq_hit_window_lab/artifacts/hit800ms_t48_qc_final_drop088104_dataset.json
```

该数据集已经完成人工 QC、人工修复和最终删视频规则。最终保留 2607 个样本、96 个视频、7 个动作类别，并保留 91 条人工重建样本，其中 `001=4`、`004=23`、`100=64`。

## 2. 数据窗口说明

本轮使用三个 QC 派生数据集：

| 数据集 | 样本数 | 视频数 | 序列长度 | 说明 |
|---|---:|---:|---:|---|
| `qc_hit600ms_t40` | 2607 | 96 | 40 | 从 QC 800ms/T48 中央裁剪 600ms 并重采样 |
| `qc_hit800ms_t48` | 2607 | 96 | 48 | 直接复用最终 QC 基础数据集 |
| `qc_hit1000ms_t64` | 2607 | 96 | 64 | 同一 QC 800ms 时间范围重采样到 T=64 的控制集 |

注意：`qc_hit1000ms_t64` 不是重新扩展到击球前后各 500ms 的真实 1000ms 窗口，而是在“不重新跑人工修复 OpenPose cache”的约束下，对同一 QC 800ms 时间范围做 T=64 重采样。因此论文中应称为 **T64 temporal-resolution control**，不能称为真正的 1000ms 时间上下文。

固定验证协议使用 seed=42 的 video-level stratified group split，验证视频为：

```text
006, 015, 019, 020, 024, 028, 029, 030, 037, 038, 043,
044, 059, 068, 070, 071, 084, 087, 100, 107, 109
```

训练样本 2123，验证样本 484，`group_overlap=0`。

## 3. 600ms 主结果

| 模型 | Best Epoch | Accuracy | Macro-F1 |
|---|---:|---:|---:|
| TCN | 19 | 0.6033 | 0.5856 |
| ST-GCN | 17 | 0.5702 | 0.4888 |
| MST-GCN | 12 | 0.4979 | 0.4820 |
| TSkel-Mamba | 14 | 0.5785 | 0.5734 |
| TT-PAMamba-v1 | 6 | 0.6178 | 0.6038 |
| TT-PAMamba-v2 full | 21 | 0.6054 | 0.5530 |

在 600ms/T40 主表中，TT-PAMamba-v1 达到最高 Macro-F1，超过 TCN `0.0182`。这说明 QC 后的 600ms 窗口对 TT-PAMamba-v1 是有竞争力的。但 TT-PAMamba-v2 full 没有超过 v1，也没有超过 TCN，说明当前 v2 的全量模块组合仍不稳定。

## 4. 窗口对照

| 窗口 | 模型 | Accuracy | Macro-F1 |
|---|---|---:|---:|
| 600ms/T40 | TCN | 0.6033 | 0.5856 |
| 600ms/T40 | TT-PAMamba-v1 | 0.6178 | 0.6038 |
| 600ms/T40 | TT-PAMamba-v2 | 0.6054 | 0.5530 |
| 800ms/T48 | TCN | 0.6756 | 0.6512 |
| 800ms/T48 | MST-GCN | 0.5248 | 0.4648 |
| 800ms/T48 | TT-PAMamba-v1 | 0.6116 | 0.5650 |
| 800ms/T48 | TT-PAMamba-v2 | 0.6302 | 0.5496 |
| T64 control | TCN | 0.6343 | 0.6442 |
| T64 control | MST-GCN | 0.5826 | 0.5290 |
| T64 control | TT-PAMamba-v1 | 0.6281 | 0.6277 |
| T64 control | TT-PAMamba-v2 | 0.5682 | 0.5174 |

这组结果不支持“600ms 是全局最强窗口”。当前单 split 下最强结果是 `800ms/T48 + TCN`，Macro-F1 为 `0.6512`。但 600ms/T40 仍有价值：在 600ms 主表内，TT-PAMamba-v1 是最强模型；同时更短窗口可作为减少相邻击球和随挥噪声的策略进行讨论。

T64 control 的 TCN 和 TT-PAMamba-v1 都较强，说明在相同时间范围下，提高时间采样密度可能有利于分类。但由于它不是新的 1000ms 上下文，论文中应把它写成 temporal resolution 对照，而不是 window length 结论。

## 5. 600ms KFold 稳定性

| 模型 | Fold 0 | Fold 1 | Fold 2 | Mean Macro-F1 | Std |
|---|---:|---:|---:|---:|---:|
| MST-GCN | 0.5536 | 0.6775 | 0.5741 | 0.6017 | 0.0542 |
| TT-PAMamba-v2 | 0.5456 | 0.6850 | 0.6162 | 0.6156 | 0.0569 |
| TCN | 0.6385 | 0.7464 | 0.5870 | 0.6573 | 0.0664 |

TCN 仍是最稳定、平均性能最高的模型。TT-PAMamba-v2 的 3-fold 平均略高于 MST-GCN，但低于 TCN。这个结果适合写成：TT-PAMamba-v2 在视频级稳定性上优于图卷积基线，但仍未超过轻量 TCN。

## 6. TT-PAMamba-v2 消融

| 变体 | Macro-F1 |
|---|---:|
| baseline | 0.5484 |
| + smooth kinematic residual | 0.5071 |
| + graph residual gate | 0.4702 |
| + phase prior | 0.5828 |
| + part scan | 0.5239 |
| full v2 | 0.5530 |

最重要的消融结论是：`phase prior` 是当前唯一明确带来提升的模块，Macro-F1 达到 `0.5828`，超过 baseline `0.5484`。但 full v2 只有 `0.5530`，说明 kinematic、dominant graph、part scan 和 gated fusion 的组合会抵消 phase prior 的收益。

论文中不应宣称所有模块逐步提升。更好的写法是：phase-centered temporal modeling is effective, while aggressive kinematic and dominant-arm graph injection remains sensitive to 2D pose noise and requires better regularization.

## 7. 类别分析

以几个代表性模型看，每类 F1 存在明显不均衡。

### qc600 TCN

| 类别 | F1 |
|---|---:|
| backhand-block | 0.819 |
| backhand-flick | 0.868 |
| backhand-topspin | 0.549 |
| forehand-drive | 0.898 |
| forehand-flick | 0.528 |
| forehand-lob | 0.000 |
| forehand-topspin | 0.438 |

### qc600 TT-PAMamba-v2

| 类别 | F1 |
|---|---:|
| backhand-block | 0.823 |
| backhand-flick | 0.886 |
| backhand-topspin | 0.610 |
| forehand-drive | 0.345 |
| forehand-flick | 0.443 |
| forehand-lob | 0.149 |
| forehand-topspin | 0.615 |

主要难点是 `forehand-lob`、`forehand-flick`、`forehand-topspin` 和部分 `forehand-drive`。其中 `forehand-lob` 在 600ms TCN 中 F1 为 0，说明短窗口可能无法提供足够的高抛/随挥上下文；T64 control 对 `forehand-lob` 明显更好，F1 达到 0.533。

## 8. 当前论文结论建议

建议论文主线调整为：

1. 构建了一个更可靠的 QC hit-window skeleton benchmark，删除错误动作和错误视频，并保留人工修复的 100 号视频样本。
2. 验证了视频级固定验证和 kfold 的必要性，避免同视频泄漏。
3. 发现轻量 TCN 在 QC 数据上非常强，是必须正视的 baseline。
4. TT-PAMamba-v1 在 600ms/T40 主表中超过 TCN，说明 phase-aware / racket-arm-aware 设计有潜力。
5. TT-PAMamba-v2 的 full 版本不稳定，但 phase prior 消融有效，提示下一步应保留 phase-centered design，弱化 noisy kinematic/graph 强注入。

## 9. 下一步建议

短期优先：

1. 补跑 `qc800_stgcn_fixed`、`qc800_tskel_mamba_fixed`、`qc1000_stgcn_fixed`、`qc1000_tskel_mamba_fixed`，让窗口对照表更完整。
2. 在 600ms 上补跑 `TT-PAMamba-v1 kfold`，因为当前 600ms 固定验证里 v1 是最强模型，但 kfold 只跑了 v2。
3. 基于 v2 消融结果设计 `TT-PAMamba-v3`：保留 phase prior，关闭或弱化 kinematic/graph/part scan。
4. 针对 `forehand-lob` 做类别策略：class-balanced sampler、focal loss 或按类 sample weight。

中期改进：

1. 做 per-class confusion matrix 可视化，重点看 forehand-lob 与 forehand-topspin/forehand-drive 的混淆。
2. 对 `phase prior only` 版本跑 3-fold，确认它的提升不是单 split 偶然。
3. 对 T64 control 的命名和论文叙事保持谨慎，避免被审稿人质疑“1000ms 没有真实扩展”。
