# QC Upper-Body Final Analysis - 2026-06-13

## 结论摘要

上半身关节点过滤实验已经完成。最终结果显示：在人工 QC 后的数据集上，去掉不可靠的下半身关节是目前最有效的数据策略之一。当前最强单 split 结果来自：

| Setting | Model | Accuracy | Macro-F1 |
|---|---|---:|---:|
| upper-body 600ms/T40 | TCN | 0.6880 | 0.6807 |

这超过此前 full-body QC suite 的最强单 split：

| Setting | Model | Accuracy | Macro-F1 |
|---|---|---:|---:|
| full-body 800ms/T48 | TCN | 0.6756 | 0.6512 |

因此，论文主线应从“只比较窗口长度”升级为：

> 经过人工 QC 后，过滤不可靠下半身关节并聚焦上半身/持拍臂区域，能显著提升 2D 骨架乒乓球细粒度动作识别。

## 数据与训练完整性

本轮 suite：

```text
runs/qc_upper_body_suite_20260609
```

最终汇总：

```text
ppq_hit_window_lab/artifacts/qc_upper_body_reports
```

完整产物：

| Artifact | Status |
|---|---|
| `experiment_summary.json` | done |
| `paper_tables.md` | done |
| `per_class_recall.csv` | done |
| 32 个 run 的 `best.pt` | done |
| 32 个 run 的 `history.json` | done |
| 32 个 run 的 `dataset_meta.json` | done |

说明：`qc600_upper_v2_ablate_kin_residual_fixed` 曾经中断后恢复，`history.json` 中有少量重复 epoch 记录，但最大 epoch 已到 60，`best.pt` 和最佳 Macro-F1 读取正常。后续训练脚本已修正续跑逻辑，新的恢复不会再重复记录。

## 600ms/T40 主结果

| Model | Accuracy | Macro-F1 | Best Epoch | 结论 |
|---|---:|---:|---:|---|
| TCN | 0.6880 | 0.6807 | 6 | 当前最强主结果 |
| TSkel-Mamba | 0.6054 | 0.5891 | 8 | 第二梯队 |
| ST-GCN | 0.5517 | 0.5408 | 15 | 中等 |
| TT-PAMamba-v1 | 0.5744 | 0.5248 | 26 | 上半身后反而下降 |
| MST-GCN | 0.4773 | 0.4726 | 11 | 较弱 |
| TT-PAMamba-v2 full | 0.4194 | 0.3746 | 36 | 不稳定，不建议作为主模型 |

与 full-body 600ms/T40 对比：

| Model | Full-Body Macro-F1 | Upper-Body Macro-F1 | Change |
|---|---:|---:|---:|
| TCN | 0.5856 | 0.6807 | +0.0951 |
| ST-GCN | 0.4888 | 0.5408 | +0.0520 |
| TSkel-Mamba | 0.5734 | 0.5891 | +0.0157 |
| TT-PAMamba-v1 | 0.6038 | 0.5248 | -0.0790 |
| TT-PAMamba-v2 full | 0.5530 | 0.3746 | -0.1784 |

上半身过滤主要强化了简单时序模型和部分图模型，但削弱了当前 TT-PAMamba 结构。这说明 TT-PAMamba 现有运动学/图/融合模块对关节点集合变化较敏感。

## 窗口对照

| Window / Control | Best Model | Best Macro-F1 | 备注 |
|---|---|---:|---|
| upper-body 600ms/T40 | TCN | 0.6807 | 最强 |
| upper-body 800ms/T48 | MST-GCN | 0.6054 | 800ms 下 TCN 为 0.5997 |
| upper-body T64 control | TCN | 0.6108 | 不是真 1000ms，只是 T64 重采样控制 |

旧结论“800ms/T48 + TCN 是最强”现在需要更新。当前最强结果已经变成 `upper-body 600ms/T40 + TCN`。

## 600ms/T40 K-Fold 稳定性

| Model | Mean Accuracy | Mean Macro-F1 | Std Macro-F1 | 结论 |
|---|---:|---:|---:|---|
| TCN | 0.7205 | 0.6835 | 0.0828 | 平均最强 |
| TT-PAMamba-v1 | 0.7127 | 0.6528 | 0.0417 | 接近 MST-GCN，更稳定 |
| MST-GCN | 0.7025 | 0.6521 | 0.0649 | 竞争力较强 |
| TT-PAMamba-v2 | 0.6308 | 0.5800 | 0.0101 | 稳定但偏弱 |

与 full-body k-fold 对比：

| Model | Full-Body Mean Macro-F1 | Upper-Body Mean Macro-F1 | Change |
|---|---:|---:|---:|
| TCN | 0.6573 | 0.6835 | +0.0262 |
| MST-GCN | 0.6017 | 0.6521 | +0.0504 |
| TT-PAMamba-v2 | 0.6156 | 0.5800 | -0.0356 |

这进一步证明上半身过滤不是偶然单 split 提升，而是在 k-fold 下也有收益。

## TT-PAMamba-v2 消融

| Variant | Macro-F1 | Interpretation |
|---|---:|---|
| baseline | 0.5464 | 关闭全部 v2 模块后反而比 full v2 强 |
| + smooth kinematic residual | 0.5386 | 轻微下降 |
| + graph residual gate | 0.5283 | 继续下降 |
| + phase prior | 0.4298 | 上半身设置下失败 |
| + part scan | 0.5819 | v2 中唯一明显有效的组件 |
| full v2 | 0.3746 | 多模块叠加严重退化 |

关键判断：

- `part scan` 在上半身表示里有效，说明 body-part temporal modeling 仍然有价值。
- `phase prior` 在 full-body 600ms 中有效，但在 upper-body 中失败，说明它可能依赖当前 feature distribution，需要重新设计。
- full v2 不应该作为论文主模型声称优越；它更适合作为失败消融与改进动机。

## 类别层面分析

`upper-body 600ms/T40 + TCN` 的 per-class F1：

| Class | F1 |
|---|---:|
| backhand-block | 0.8434 |
| backhand-flick | 0.8974 |
| backhand-topspin | 0.5366 |
| forehand-drive | 0.7677 |
| forehand-flick | 0.6517 |
| forehand-lob | 0.5714 |
| forehand-topspin | 0.4970 |

最重要变化是 `forehand-lob`：

| Setting | forehand-lob F1 |
|---|---:|
| full-body 600ms/T40 + TCN | 0.0000 |
| full-body 800ms/T48 + TCN | 0.2326 |
| upper-body 600ms/T40 + TCN | 0.5714 |

这几乎可以作为论文里最强的数据证据：下半身噪声不是均匀扰动，而是会严重破坏某些细粒度类别，尤其是 `forehand-lob`。

仍然较弱的类别是：

- `forehand-topspin`: F1 0.4970
- `backhand-topspin`: F1 0.5366

下一步模型改进应聚焦 topspin 类之间的轨迹和相位差异，而不是再引入下半身。

## 论文建议

### 应该写进主表

1. Full-body QC 结果，作为旧基线。
2. Upper-body QC 结果，作为新的主要结果。
3. 600ms/T40、800ms/T48、T64 control 的窗口对照。
4. 600ms/T40 k-fold 稳定性。
5. TT-PAMamba-v2 消融，作为负结果和模型修正依据。

### 论文主叙事建议

不要把当前稿件写成“TT-PAMamba 全面超过所有 baseline”。真实结果不支持这一点。

更稳妥、更有价值的叙事是：

> 本文构建了一个经过人工 QC 的乒乓球 hit-window 2D 骨架基准，并发现低质量下半身关节会显著干扰细粒度击球动作识别。通过上半身关节点过滤与 600ms hit-centered window，轻量 TCN 达到当前最佳结果；同时，TT-PAMamba 的消融揭示了 part-level temporal scan 的潜力和复杂图/相位模块在噪声 2D pose 下的风险。

### 下一步最值得跑的实验

1. `upper_clean` 对照：去掉左右髋，只保留头颈双臂，验证髋关节是否仍有噪声。
2. `arms_only` 对照：只保留颈肩肘腕，验证细粒度击球动作是否几乎完全由手臂决定。
3. TT-PAMamba-light：
   - upper-body only,
   - remove heavy graph gate,
   - keep part scan,
   - redesign phase module as soft temporal weighting rather than strong feature injection.
4. 针对 topspin 类的错误分析，重点看 `forehand-topspin` 与 `backhand-topspin` 的混淆矩阵和动作片段。

## 当前推荐结论

当前论文实验的最强可报告结论是：

> 在最终 QC 数据集上，`upper-body 600ms/T40 + TCN` 达到 `68.80%` Accuracy 和 `68.07%` Macro-F1，是目前所有已完成实验中的最佳单 split 结果；在 3-fold video-level 验证中，upper-body TCN 也达到 `68.35%` mean Macro-F1，超过 full-body TCN 的 `65.73%`。这表明对于 2D 乒乓球骨架动作识别，过滤不可靠下半身关节比单纯增加窗口长度更关键。
