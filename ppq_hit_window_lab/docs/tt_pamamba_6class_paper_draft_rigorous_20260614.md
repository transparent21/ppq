# 面向乒乓球击球识别的上半身 Strokelet Mamba 网络

## 摘要

基于二维人体骨架的乒乓球击球动作识别具有短时、细粒度和上肢主导等特点。与 RGB 视频相比，二维骨架输入更加紧凑，也减少了背景和外观因素的影响；但在真实训练或比赛视频中，二维姿态估计仍容易受到遮挡、多人干扰、画面裁切和关节点抖动影响。本文围绕六类乒乓球击球动作识别任务，构建了一个质量控制后的 hit-centered 上半身骨架评估协议，固定采用 `600ms/T40` 短时窗口和 `upper_hips` 关节点集合，以减少下半身不稳定关键点和非击球阶段噪声的影响。在此基础上，本文提出 TT-PAMamba-v3-Strokelet-NoAttn。该模型不将 Mamba-style scan 或 part-level modeling 作为单独原创模块，而是将其用于显式构造的 strokelet kinematic token。具体而言，模型围绕 wrist-elbow-shoulder 上肢运动链编码相对轨迹、速度、速度变化、臂角变化、局部曲率和短跨度微运动描述子，并通过轻量双向 Mamba-style temporal scan、part-level auxiliary branch 与 gated mean pooling 完成分类。在当前固定 video-level 验证划分上，TT-PAMamba-v3-Strokelet-NoAttn 取得 `0.7740` Accuracy 和 `0.7653` Macro-F1，高于本地 TCN 对照结果 `0.7150` Accuracy 和 `0.7539` Macro-F1。复用的历史消融结果显示，在当前数据规模和二维姿态噪声条件下，额外 motion attention pooling 将 Macro-F1 降至 `0.7225`，提示更强的关键帧注意力机制未必适合该设置。需要强调的是，本文结果基于固定验证集而非独立测试集，结论主要适用于当前数据协议与任务定义。

**关键词**：乒乓球动作识别；二维骨架；细粒度动作识别；Strokelet；Mamba-style temporal modeling；上半身关键点

## 1. 引言

乒乓球击球动作识别是细粒度体育动作理解中的一个典型任务。不同击球类别之间往往共享相似的准备姿态、身体朝向和场景背景，真正具有区分性的线索集中在击球前后较短时间内的手腕、肘部和肩部协同运动。由于击球动作速度快、类别边界细，模型既需要捕捉局部短时运动模式，也需要对上肢运动链进行较稳定的表示。

二维人体骨架为该任务提供了一种轻量输入形式。与直接使用 RGB 图像相比，骨架序列去除了大量外观和背景信息，有利于在样本规模有限的情况下进行动作建模。然而，二维姿态估计也存在明显局限：缺少深度信息，关键点可能受遮挡和画面裁切影响，并且在多人场景中可能出现身份切换或局部抖动。前期数据检查显示，当前数据中膝盖、脚踝等下半身关键点可靠性较低，且与击球类别的直接关联有限。因此，本文采用上半身和左右髋部参考点构成的 `upper_hips` 关节点集合，保留头颈、肩、肘、腕和躯干参考信息，同时减少下半身噪声。

时间窗口同样影响识别效果。过长窗口可能引入相邻击球、移动步伐和随挥末段噪声；过短窗口则可能缺失引拍和击球后的必要动态。本文将任务固定为 hit-centered `600ms/T40` 骨架序列识别，即围绕击球时刻截取 600ms 窗口并重采样为 40 帧。该设置并不意味着其他窗口在所有情况下无效，而是当前实验中更适合聚焦击球附近的判别性运动。

在模型方面，TCN 在该任务中是一个强对照，说明短时局部时序模式十分重要。但普通 TCN 通常需要从原始坐标中隐式学习速度、角度和局部曲率等运动几何关系。本文的核心思路是先把这些与乒乓球上肢击球相关的微轨迹线索显式编码为 strokelet token，再使用轻量 Mamba-style temporal scan 进行序列建模。本文不声称 Mamba、双向扫描或 part-level modeling 是新的通用模块；方法贡献主要在于将这些已有思想克制地结合到上肢 strokelet 表示中，并验证其在当前乒乓球骨架识别协议下的有效性。

本文贡献概括如下：

1. 构建并固定了一个用于六类乒乓球击球识别的 QC hit-centered upper-body skeleton protocol，包括 `600ms/T40` 窗口、`upper_hips` 关节点集合和 video-level 固定验证划分。
2. 提出 Strokelet Kinematic Representation，将 wrist-elbow-shoulder 上肢微轨迹、速度、速度变化、臂角变化、局部曲率和短跨度微运动描述子显式编码为时序 token。
3. 设计 TT-PAMamba-v3-Strokelet-NoAttn，将 strokelet token 输入轻量 Mamba-style temporal scan 和 part-level auxiliary branch，并通过实验观察到 motion attention pooling 在当前设置下不带来收益。

## 2. 相关工作

### 2.1 骨架动作识别

骨架动作识别通常基于人体关键点序列建模人体结构和时序变化。图卷积网络适合表达关节拓扑关系，时序卷积网络对局部运动模式具有较强归纳偏置，Transformer 和状态空间模型则更强调长程依赖建模。本文不试图替代这些通用框架，而是关注乒乓球击球识别这一短时、上肢主导、类别差异细微的具体场景。

### 2.2 细粒度体育动作识别

体育动作识别常需要处理动作阶段、器械交互和局部轨迹差异。对于乒乓球击球，手腕、肘部和肩部之间的运动链是区分类别的重要线索。由于本文仅使用人体二维骨架，不引入球、球拍、RGB 外观或深度信息，因此模型需要从有限的上肢关键点中尽可能稳定地提取运动几何特征。

### 2.3 Mamba-style 序列建模

状态空间模型和 Mamba-style selective scan 为长序列建模提供了高效选择。近期已有工作将相关思想用于骨架动作识别，并探索双向扫描、多方向扫描和部件级建模。因此，本文不把 Mamba-style scan 本身作为原创贡献，而是将其作为一种轻量时序建模工具，用于处理任务特定的 strokelet token 序列。

> 注：本节仍需要补充真实引用。正式论文中不能使用泛泛的占位文献，需要用户提供或授权检索 ST-GCN、TCN、Mamba、骨架 Mamba、乒乓球/拍类运动识别等相关论文。

## 3. 数据集与评估协议

本文研究六类乒乓球击球动作识别。每个样本为击球时刻附近的二维骨架序列：

```text
X in R^{T x V x C}
```

其中 `T=40`，`V=14`，`C=3`，分别表示时间步、关节点数量以及 `(x, y, confidence)`。类别包括：

| Label | Class |
|---:|---|
| 0 | backhand-block |
| 1 | backhand-flick |
| 2 | backhand-topspin |
| 3 | forehand-drive |
| 4 | forehand-flick |
| 5 | forehand-lob |

数据集由质量控制后的 `600ms/T40` 骨架窗口派生而来，共 `2223` 个样本、`76` 个视频。训练集包含 `1816` 个样本，验证集包含 `407` 个样本。划分采用固定 video-level 验证方案，同一视频不会同时出现在训练集和验证集中；当前记录中 `group_overlap_count=0`。

本文使用 Accuracy 和 Macro-F1 评估模型，其中 Macro-F1 作为主指标。由于类别分布并不完全均衡，例如 `forehand-lob` 样本少于其他类别，Macro-F1 能更好反映各类别平均表现。需要说明的是，当前实验没有独立测试集，因此本文所有结果应理解为固定验证集结果，而不是严格的外部泛化证明。

## 4. 方法

### 4.1 总体框架

TT-PAMamba-v3-Strokelet-NoAttn 的流程如下：

```text
Input upper-body skeleton
-> body-centric normalization
-> dominant-arm estimation
-> strokelet kinematic tokenization
-> strokelet encoder
-> weak residual bidirectional Mamba-style scan
-> part-level auxiliary branch
-> gated mean pooling
-> classifier
```

模型的核心不是增加复杂分支，而是先构造任务相关的上肢微轨迹表示，再使用克制的时序建模和聚合方式。

### 4.2 上半身归一化与主导手臂估计

给定上半身骨架序列，模型首先进行以身体为中心的坐标归一化，以减小个体位置、尺度和拍摄距离差异。随后依据左右手腕在窗口内的运动幅度估计主导手臂。该过程不依赖额外手工标注，用于确定更可能承载击球动作的 wrist-elbow-shoulder 运动链。

### 4.3 Strokelet Kinematic Representation

本文将击球窗口中的短时上肢微运动称为 strokelet。对每个时间步，模型围绕主导手腕、肘部和肩部构造以下特征：

- wrist、elbow、shoulder 的相对位置；
- wrist 和 elbow velocity；
- wrist speed delta；
- arm angle delta；
- local wrist curvature；
- 3-frame 和 5-frame wrist/elbow displacement；
- wrist、elbow、shoulder confidence。

这些特征将原始坐标中的运动几何显式化。该设计受到 TCN 强表现的启发：局部短时模式对任务重要，但显式运动表示可能减少模型从 noisy 2D pose 中自行学习基础几何关系的负担。

### 4.4 Mamba-style Temporal Scan

Strokelet token 经轻量 MLP encoder 映射到隐藏空间后，输入弱残差双向 Mamba-style scan。前向分支建模从引拍到击球再到随挥的时间演化，后向分支补充反向上下文。输出通过小幅残差门控写回：

```text
H' = H + gamma * (BiScan(LN(H)) - LN(H))
```

其中 `gamma` 为可学习门控参数。本文使用 “Mamba-style” 表述，是因为该模块借鉴选择性扫描/状态空间序列建模思想，但论文贡献不在于提出新的通用状态空间结构。

### 4.5 Part-level Auxiliary Branch 与 Gated Mean Pooling

除主导上肢 strokelet 序列外，模型还构造 dominant arm、left arm、right arm、torso 和 shoulder reference 等部件 token，用于补充身体朝向和上肢结构信息。最终聚合采用 gated mean pooling，而不是额外 motion attention pooling。实验显示，motion attention pooling 在当前数据规模下会降低验证集 Macro-F1，可能原因是二维骨架噪声会使注意力机制放大偶发抖动或错误关键点。

## 5. 实验设置

所有模型均使用六类 `600ms/T40` 上半身骨架输入。主模型训练配置为 AdamW 优化器，learning rate 为 `1e-3`，batch size 为 `32`，weight decay 为 `1e-4`，训练 `60` epoch，使用 AMP。训练过程中以验证集 Macro-F1 选择最佳 checkpoint。

对比模型包括 TCN、ST-GCN、MST-GCN、TSkel-Mamba、TT-PAMamba-v1、TT-PAMamba-v2、TT-PAMamba-v4-PartQuery 和本文主模型 TT-PAMamba-v3-Strokelet-NoAttn。TCN 结果采用本地 leave-one-class 汇总 artifact 中的六类口径结果，其来源为 `runs/qc_upper_body_suite_20260609/qc600_upper_tcn_fixed/best_confusion_matrix.csv`。

## 6. 实验结果

### 6.1 主结果

| Model | Accuracy | Macro-F1 |
|---|---:|---:|
| TT-PAMamba-v3-Strokelet-NoAttn | 0.7740 | 0.7653 |
| TCN | 0.7150 | 0.7539 |
| TT-PAMamba-v4-PartQuery | 0.6167 | 0.6735 |
| TSkel-Mamba | 0.5799 | 0.6038 |
| ST-GCN | 0.5381 | 0.5802 |
| TT-PAMamba-v1 | 0.5430 | 0.5330 |
| MST-GCN | 0.5086 | 0.5169 |
| TT-PAMamba-v2 | 0.3956 | 0.3903 |

在当前固定验证协议下，TT-PAMamba-v3-Strokelet-NoAttn 取得最高 Macro-F1。相较本地 TCN 六类口径结果，主模型 Macro-F1 高 `0.0114`，Accuracy 高 `0.0590`。该结果支持 strokelet 表示和轻量时序建模在当前任务中的有效性，但优势幅度较克制，不应被解释为跨数据集或跨场景泛化结论。

### 6.2 每类表现

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| backhand-block | 0.8642 | 0.8434 | 0.8537 | 83 |
| backhand-flick | 0.8986 | 0.8267 | 0.8611 | 75 |
| backhand-topspin | 0.8000 | 0.9067 | 0.8500 | 75 |
| forehand-drive | 0.9524 | 0.4444 | 0.6061 | 45 |
| forehand-flick | 0.5673 | 0.6860 | 0.6211 | 86 |
| forehand-lob | 0.7660 | 0.8372 | 0.8000 | 43 |

模型在 backhand-block、backhand-flick、backhand-topspin 和 forehand-lob 上表现较稳定。相对薄弱的类别是 forehand-drive 和 forehand-flick，说明前手侧部分细粒度动作之间仍存在混淆。由于本文仅使用人体骨架，缺少球拍轨迹、球路和击球点外观信息，这类相近动作的判别仍有困难。

## 7. 消融实验

当前 v3 消融暂时复用历史训练结果。需要说明的是，除最终 no-attention 确认 run 外，部分消融是在旧的 full 配置下完成的，因此该表更适合作为模块敏感性分析，而不是严格的最终架构逐项因果证明。

| Variant | Main change | Accuracy | Macro-F1 | Note |
|---|---|---:|---:|---|
| TT-PAMamba-v3-Strokelet-NoAttn | final no-attention configuration | 0.7740 | 0.7653 | official final run |
| + motion attention pooling | add motion attention pooling | 0.7346 | 0.7225 | reused old full run |
| raw joint token | replace strokelet tokenizer with raw joint token | 0.7125 | 0.7131 | reused historical ablation |
| no dominant arm | disable dominant-arm selection | 0.5160 | 0.4949 | reused historical ablation |
| no velocity features | remove wrist/elbow velocity features | 0.7568 | 0.7500 | reused historical ablation |
| no geometry features | remove angle/curvature geometry features | 0.6830 | 0.6785 | reused historical ablation |
| no micro-motion features | remove 3/5-frame micro-motion descriptor | 0.7518 | 0.7415 | reused historical ablation |
| no temporal scan | remove Mamba-style temporal scan | 0.7125 | 0.7081 | reused historical ablation |
| no part branch | remove part-level auxiliary branch | 0.7297 | 0.7310 | reused historical ablation |

结果表明，额外 motion attention pooling 在当前设置下未带来收益，反而降低验证集 Macro-F1。较谨慎的解释是，在样本规模有限、二维姿态存在抖动的情况下，关键帧注意力可能放大噪声或偶发错误关键点。历史消融还提示 dominant-arm selection、geometry features、temporal scan 和 part branch 对模型表现较敏感；但由于这些消融与最终 no-attention 配置并非完全同一基准，本文仅将其作为辅助证据，而不作过强因果解释。

需要指出，若要严格证明每个子模块对最终 no-attention 架构的独立贡献，仍需在相同默认配置下补跑去除 velocity、geometry、micro-motion、temporal scan 和 part branch 的对照实验。因此，本文对消融结果采用克制解释：它们支持当前设计方向的合理性，但尚不足以构成完备的模块级证明。

## 8. 讨论

本研究的主要观察有两点。第一，数据协议对细粒度乒乓球识别非常关键。上半身关节点过滤和 `600ms/T40` hit-centered 窗口能够减少与击球类别无关的噪声，使模型更集中于击球附近的上肢微轨迹。第二，模型复杂度并非越高越好。在当前数据规模下，显式 strokelet 表示加克制的时序建模优于加入额外 motion attention pooling。

同时，本文结果也暴露出若干不足。forehand-drive 的 recall 仅为 `0.4444`，forehand-flick 的 F1 为 `0.6211`，说明模型对部分前手细粒度动作仍不稳定。造成该问题的原因可能包括类别间轨迹差异较小、二维骨架缺少球拍和球路信息、样本数量有限以及验证视频分布差异。后续可以结合混淆矩阵和失败案例进一步分析。

## 9. 局限性

本文有以下局限：

1. 当前没有独立测试集，结果只能说明固定 video-level 验证集表现。
2. 数据规模较小，且六类任务是从 QC 数据集中派生的固定口径。
3. 模型只使用二维人体骨架，不包含 RGB、球、球拍、深度或 IMU 信息。
4. v3 的完整模块消融尚不充分，目前只有 motion attention pooling 的可追溯消融。
5. 部分 baseline 和消融数字来自历史整理或不同阶段的本地汇总，正式投稿前应尽量补齐统一 artifact。
6. 相关工作引用尚未核验，正式论文需要补充真实文献并避免占位引用。

## 10. 结论

本文面向六类乒乓球击球动作识别，构建了质量控制后的 `600ms/T40` 上半身骨架协议，并提出 TT-PAMamba-v3-Strokelet-NoAttn。该模型显式编码上肢 strokelet kinematic token，并结合轻量 Mamba-style temporal scan、part-level auxiliary branch 和 gated mean pooling 进行分类。在当前固定验证协议下，模型取得 `0.7740` Accuracy 和 `0.7653` Macro-F1，高于本地 TCN 六类口径结果。复用消融结果显示，额外 motion attention pooling 在当前数据设置下会降低性能，其他子模块对性能也表现出一定敏感性。总体而言，本文结果支持“任务特定上肢微轨迹表示 + 克制时序建模”作为当前二维骨架乒乓球击球识别任务的一种有效方案，但其泛化能力和各模块独立贡献仍需更完整的测试集和统一口径消融实验验证。

## 参考文献占位说明

正式版本需要补充并核验以下文献类别：

1. 骨架动作识别基础方法：ST-GCN、2s-AGCN、CTR-GCN 等。
2. 时序卷积动作识别或 TCN baseline 相关文献。
3. Mamba / selective state space model 原始论文。
4. Skeleton Mamba、part-level Mamba、multi-directional scan 等相关工作。
5. 乒乓球或拍类运动动作识别相关论文。

在引用核验完成前，不应在正文中编造作者、年份、会议或性能指标。
