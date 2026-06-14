# TT-PAMamba 六类 600ms/T40 论文严谨性审查与写作计划

日期：2026-06-14

本文档用于约束后续论文写作口径。目标不是把 TT-PAMamba-v3-Strokelet 包装成“全新理论”，而是在代码、数据和实验结果能够支撑的范围内，形成一篇真实、克制、可追溯的计算机视觉/深度学习应用型论文。

## 1. 当前工作真实定位

### 1.1 真实创新点

当前最能成立的创新点是任务适配型方法创新，而不是通用骨架动作识别理论创新。

1. 数据协议层面：构建并固定了面向乒乓球击球识别的 QC hit-centered upper-body skeleton protocol。具体包括人工质检后的击球窗口、`600ms/T40` 短时窗口、`upper_hips` 关节点集合、video-level 固定验证划分。
2. 表示层面：提出 Strokelet Kinematic Representation，把 wrist-elbow-shoulder 上肢短时微轨迹、速度、速度变化、臂角变化、局部曲率和 3/5 帧微运动描述子显式编码为输入 token。
3. 模型层面：将轻量 Mamba-style temporal scan 和 part-level auxiliary branch 用于 strokelet token 序列，并在实验中验证了不使用额外 motion attention pooling 的版本更适合当前数据规模。

### 1.2 只能算工程改进或模块组合的部分

以下内容不能被写成强原创：

| 模块/思想 | 更准确的定位 | 不能写成 |
|---|---|---|
| Mamba-style scan | 借鉴状态空间序列建模思想并用于 strokelet token | 首次将 Mamba 用于骨架动作识别 |
| bidirectional scan | 常见的双向时序建模策略 | 首次提出双向扫描 |
| part-level branch | 上肢部件建模的任务适配 | 首次提出 part-level skeleton modeling |
| gated mean pooling | 简洁稳定的聚合选择 | 新型注意力机制 |
| upper-body filtering | 基于数据质量观察的预处理策略 | 通用人体动作识别最佳骨架选择 |
| 六类数据口径 | 当前论文任务定义与数据构建选择 | 对原始完整类别集的全面泛化证明 |

### 1.3 容易夸大的表述

建议避免：

- “首次提出基于 Mamba 的乒乓球动作识别模型。”
- “显著超过所有 baseline。”
- “证明模型具有强泛化能力。”
- “解决了乒乓球细粒度动作识别问题。”
- “motion attention 无效。”
- “下半身关节点没有价值。”

建议改写为：

- “本文结合 Mamba-style temporal scan 与任务特定 strokelet 表示，用于 2D 上半身骨架下的乒乓球击球识别。”
- “在当前固定 video-level 验证划分上取得更高 Macro-F1。”
- “结果说明该表示在当前 QC 数据和短时窗口设置下具有较好的验证集表现。”
- “motion attention pooling 在当前数据规模和噪声条件下未带来收益。”
- “本文观察到当前视频中的下半身关键点可靠性较低，因此采用上半身关节点作为更稳健的输入选择。”

## 2. 实验结果能支撑什么

### 2.1 可以支撑的结论

1. 在当前六类 `600ms/T40 + upper_hips + fixed_videos` 设置下，TT-PAMamba-v3-Strokelet-NoAttn 的验证集 Macro-F1 为 `0.7653`，Accuracy 为 `0.7740`。
2. 在本地 TCN 六类口径结果作为对照时，TT-PAMamba-v3-Strokelet-NoAttn 高于 TCN：Macro-F1 `0.7653` vs `0.7539`，Accuracy `0.7740` vs `0.7150`。
3. 当前可复用历史消融显示：加入 motion attention pooling 后 Macro-F1 从 `0.7653` 降至 `0.7225`，说明该注意力聚合在当前设置下不是有益组件；其他历史消融可作为模块敏感性分析，但不宜写成严格最终架构消融。
4. per-class 结果显示 backhand-block、backhand-flick、backhand-topspin、forehand-lob 表现较好，forehand-drive 和 forehand-flick 仍是相对薄弱类别。
5. video-level 固定验证划分记录 `group_overlap_count=0`，能降低同视频泄漏风险。

### 2.2 目前不能支撑的结论

1. 不能声称达到了通用或跨场景泛化，因为目前没有独立测试集，也没有跨拍摄场景/跨运动员外部验证。
2. 不能声称优于所有 SOTA 骨架动作识别方法，因为未做系统文献对比和统一复现。
3. 不能声称每个模块都有严格正向贡献，因为历史消融和最终 no-attention 架构口径不完全一致，其他 strokelet 子特征、temporal scan、part branch 等仍缺同一默认配置下的完整消融。
4. 不能声称六类任务等价于原始完整类别任务。六类数据集是明确派生口径，需要在数据来源记录中可追溯。
5. 不能用当前结果证明 attention 类方法普遍无效，只能说明本实现和当前数据设置下不优。

## 3. 更适合的论文包装类型

建议定位为：

> 面向细粒度乒乓球击球识别的任务适配型骨架动作识别方法与实验验证工作。

不建议定位为：

- 强理论方法创新论文；
- 通用骨架动作识别 SOTA 论文；
- 完整体育动作识别系统论文；
- 多模态乒乓球击球理解论文。

更合适的投稿/写作类型：

- 中文核心/课程论文/毕业论文中的应用型深度学习论文；
- EI 会议中的任务适配方法论文；
- 偏实验验证的计算机视觉应用论文。

## 4. 克制贡献点

### 贡献点 1：QC hit-centered upper-body skeleton protocol

- 对应代码/文件：
  - `ppq_hit_window_lab/artifacts/qc_window_datasets/qc_hit600ms_t40_6class_dataset.json`
  - `ppq_hit_window_lab/artifacts/qc_window_datasets/qc_hit600ms_t40_6class_dataset_summary.json`
  - `runs/qc_upper_body_v3_default_noattn_6class_suite_20260614/qc600_6c_v3_default_noattn_fixed/dataset_meta.json`
- 解决的问题：原始 2D 骨架中下半身关节点受遮挡和估计误差影响较大，过长窗口会引入相邻击球或随挥噪声。
- 实验支撑：最终协议下主模型在验证集取得 `0.7653` Macro-F1；`dataset_meta.json` 记录训练/验证视频划分无重叠。
- 边界：这不是证明上半身骨架在所有体育动作中最优；它只是在当前乒乓球击球数据上的合理输入选择。

### 贡献点 2：Strokelet Kinematic Representation

- 对应代码：
  - `src/action_models.py::TTPAMambaV3StrokeletClassifier`
  - 关键开关：`tokenizer`, `use_velocity_features`, `use_geometry_features`, `use_micro_motion_features`
- 解决的问题：TCN 表现较强说明局部短时运动模式重要，但从原始坐标隐式学习速度、曲率和臂角变化对小数据集不一定稳定。
- 实验支撑：完整 no-attention v3 在当前设置下高于本地 TCN 六类口径结果。
- 边界：已有历史消融覆盖 `raw_joint`、去速度、去几何、去微运动等变体，但多数不是在最终 no-attention 默认配置下统一重跑，因此不能逐项严格证明每个 strokelet 子特征都有效。

### 贡献点 3：轻量 Strokelet Mamba temporal modeling 与克制聚合

- 对应代码：
  - `src/action_models.py::TTPAMambaV3StrokeletClassifier`
  - 关键开关：`use_temporal_scan`, `use_part_branch`, `use_motion_attention`
- 解决的问题：击球动作存在短时阶段演化，strokelet token 需要时序上下文；同时小规模 noisy 2D pose 不适合过强关键帧注意力。
- 实验支撑：默认 no-attention 版本 Macro-F1 `0.7653`；加入 motion attention pooling 后降至 `0.7225`。
- 边界：目前可说明 motion attention pooling 在当前实现中不优；历史消融提示 temporal scan 和 part branch 对性能敏感，但仍需最终统一口径复验。

## 5. 论文结构建议

### Introduction

应该写：

- 乒乓球击球识别是细粒度、短时、上肢主导的动作识别任务。
- 2D pose 具有轻量和隐私优势，但也受遮挡、缺深度、关键点噪声影响。
- 当前数据观察显示下半身关节点不稳定，因此采用 upper-body skeleton。
- TCN 是强 baseline，说明短时局部模式重要；本文进一步显式编码上肢微轨迹。

不能写：

- 不要宣称解决所有乒乓球动作识别问题。
- 不要声称首次使用 Mamba 或首次提出 part-level modeling。
- 不要把验证集结果写成独立测试集泛化证明。

需要补充：

- 若要写相关工作，需要用户提供确认过的文献列表或允许联网检索。

谨慎句：

- “实验结果表明”应限定为“在当前固定验证协议下”。

### Related Work

应该写：

- 骨架动作识别：GCN/TCN/Transformer/SSM 的常见思路。
- 体育细粒度动作识别：强调动作阶段、局部轨迹、运动链。
- Mamba/state-space 模型：作为序列建模工具，而非本文原创点。

不能写：

- 不要编造具体论文细节、年份、作者或指标。

需要补充：

- ST-GCN、TCN、Mamba、骨架 Mamba、乒乓球/拍类运动动作识别的真实引用条目。

谨慎句：

- “已有研究表明……”需要真实引用支撑，否则改成“相关方法通常……”。

### Method

应该写：

- 问题定义：`X in R^{T x V x C}`，`T=40`，`V=14`，`C=3`。
- upper-body normalization、dominant-arm estimation、strokelet tokenization、Mamba-style scan、part branch、gated mean pooling。
- 明确 final model 不包含 motion attention pooling。

不能写：

- 不要把所有旧 TT-PAMamba-v1/v2 模块都写进主方法。
- 不要写 frequency branch、phase MTI 等当前 v3 主模型未使用或未作为主贡献的模块。

需要补充：

- 如果要给公式，需要确认代码中的具体特征维度和计算细节。

谨慎句：

- “Mamba-style”比“标准 Mamba”更安全，除非确认实现完全等同标准 Mamba block。

### Experiments

应该写：

- 数据集来源、六类派生规则、训练/验证划分、没有独立测试集。
- 训练配置：AdamW、lr `1e-3`、batch size `32`、weight decay `1e-4`、epochs `60`、AMP。
- 指标：Accuracy 和 Macro-F1，主指标 Macro-F1。
- TCN 结果目前来自本地 leave-one-class 汇总 artifact，若正式投稿应整理成统一 summary 格式。

不能写：

- 不要写测试集结果。
- 不要写跨数据集泛化。

需要补充：

- 硬件、训练耗时、参数量/FLOPs 如需写复杂度分析还需计算。

谨慎句：

- “验证集”不要写成“测试集”。

### Ablation Study

应该写：

- 当前可复用历史消融包括 raw joint token、no dominant arm、no velocity、no geometry、no micro-motion、no temporal scan、no part branch 和 motion attention。
- 需要明确这些消融多数不是在最终 no-attention 默认架构下统一重跑，因此只能作为辅助分析。

不能写：

- 不要声称 strokelet 的每个子特征都已在最终配置下被严格验证。

需要补充：

- 若要投稿级严格消融，需要在最终 no-attention 默认配置下重跑 `raw_joint`、no velocity、no geometry、no micro-motion、no temporal scan、no part branch。

谨慎句：

- “该模块有效”要限定为“历史消融提示”或“在当前复用结果中表现出敏感性”。

### Discussion

应该写：

- 为什么 v3 比 TCN 好：可能来自任务特定显式运动几何，而不是单纯 Mamba。
- 为什么 motion attention 下降：可能是小样本/noisy pose 下过拟合或放大错误关键帧。
- 哪些类别仍弱：forehand-drive、forehand-flick。

不能写：

- 不要把推测写成确定因果。

需要补充：

- 混淆矩阵图或错误案例截图可增强讨论。

谨慎句：

- 使用“可能”“提示”“在当前设置下”。

### Limitation

应该写：

- 无独立测试集。
- 数据规模有限，且六类口径是派生任务定义。
- 仅用 2D skeleton，缺少球拍/球轨迹/RGB 信息。
- 消融口径尚不完全统一。
- TCN baseline 虽有本地来源，但需要整理进统一 suite/report 格式。

### Conclusion

应该写：

- 总结当前验证协议下的结果和适用边界。
- 不过度外推。

不能写：

- 不要使用“全面解决”“广泛适用”等泛化词。

## 6. 下一步建议

1. 若用于正式论文提交，优先把 TCN 的本地 six-class 结果整理进统一 suite/report 格式，使 TCN 行也有 `history.json`、`dataset_meta.json` 和 summary。
2. 若时间允许，在最终 no-attention 默认配置下补严格 v3 消融：`raw_joint`、no velocity、no geometry、no micro-motion、no temporal scan、no part branch。
3. 补一张 confusion matrix 图和每类 F1 柱状图，用于支撑 forehand-drive / forehand-flick 的失败分析。
4. 文献部分不要继续使用占位引用；需要用户提供论文列表，或授权联网检索并核验引用。
