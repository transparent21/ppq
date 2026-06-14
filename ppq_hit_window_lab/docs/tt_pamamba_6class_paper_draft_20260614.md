# 面向细粒度乒乓球击球识别的上半身 Strokelet Mamba 网络

## 摘要

基于单目二维骨架的乒乓球击球动作识别具有显著的细粒度、短时序和上肢主导特征。真实比赛或训练视频中的下半身关键点常受到遮挡、画面截断、多人干扰和姿态估计抖动影响，直接使用全身骨架容易引入与击球类别无关的噪声。针对这一问题，本文构建了一套面向乒乓球击球识别的质量控制上半身骨架协议，并固定采用击球中心 `600ms/T40` 短时窗口，使模型聚焦于引拍、击球和随挥附近的判别性运动。进一步地，本文提出 TT-PAMamba-v3-Strokelet，一种面向上肢微轨迹建模的轻量 Mamba-style 时序网络。该方法显式构造 wrist-elbow-shoulder strokelet 表示，编码主导手臂相对轨迹、腕肘速度、速度变化、臂角变化、局部曲率和短跨度微运动描述子，再通过弱残差双向 Mamba-style scan 与 part-level 辅助分支建模击球窗口内的动态演化。实验表明，在六类 `600ms/T40` 上半身骨架协议下，TT-PAMamba-v3-Strokelet-NoAttn 取得 `0.7740` Accuracy 和 `0.7653` Macro-F1，超过 TCN baseline 的 `0.6627` Accuracy 和 `0.6958` Macro-F1。消融结果显示，额外 motion attention pooling 会使 Macro-F1 降至 `0.7225`，说明在当前小规模 noisy 2D pose 场景下，克制的 gated mean pooling 比额外关键帧注意力更稳定。

**关键词**：乒乓球动作识别；二维骨架；上半身关键点；Strokelet；Mamba；细粒度识别

## 1. 引言

乒乓球击球动作识别是细粒度体育动作理解中的典型问题。不同击球类别之间往往共享相似的准备姿态和身体朝向，真正具有判别性的差异集中在击球瞬间附近的手腕、肘部和肩部协同运动。相较 RGB 视频，二维人体骨架具有隐私友好、数据紧凑、背景干扰小等优点，但也面临缺少深度、关键点抖动和局部遮挡等问题。

在真实乒乓球视频中，下半身关键点对动作类别的直接贡献有限，却更容易受到球台遮挡、画面裁剪和姿态估计失败影响。前期实验表明，上半身关键点过滤能够显著提升模型稳定性。因此，本文采用 `upper_hips` 骨架集合，保留头颈、双肩、双肘、双腕和双髋参考点，去除膝盖和脚踝等低可靠性关键点。

时间窗口同样关键。过长窗口会引入相邻击球、无关移动和随挥末段噪声；过短窗口则可能丢失必要的引拍和击球后动态。本文固定采用 hit-centered `600ms/T40` 窗口，在统一时间尺度上描述击球附近的短时运动演化。

模型方面，轻量 TCN 在该任务中是强 baseline，说明局部时序模式十分重要。然而，普通时序卷积通常需要从原始坐标中隐式学习速度、角度和曲率等几何运动线索。本文将这些乒乓球上肢击球机理显式编码为 strokelet token，使后续时序模块可以直接建模任务相关的微轨迹序列。

本文贡献如下：

1. 构建面向细粒度乒乓球击球识别的质量控制上半身骨架协议，统一使用 `600ms/T40` hit-centered 窗口和 video-level 固定验证协议。
2. 提出 Strokelet Kinematic Representation，显式编码 wrist-elbow-shoulder 上肢微轨迹、速度、速度变化、臂角变化、局部曲率和短跨度微运动描述子。
3. 设计 TT-PAMamba-v3-Strokelet-NoAttn，通过弱残差双向 Mamba-style scan 和 part-level 辅助分支建模 strokelet 序列，并证明额外 motion attention pooling 在当前数据规模下会降低泛化性能。

## 2. 相关工作

### 2.1 骨架动作识别

骨架动作识别方法通常基于图卷积、时序卷积、Transformer 或状态空间模型建模人体关键点序列。图卷积善于表达关节拓扑关系，时序卷积在短序列局部动态上具有稳定归纳偏置，Transformer 和状态空间模型则更关注长程依赖。与通用动作数据集不同，乒乓球击球动作的类别差异更细微，判别信息更集中于上肢局部运动，因此需要更具任务特征的输入表示。

### 2.2 细粒度体育动作识别

体育动作识别常依赖阶段、轨迹和身体局部动力链。乒乓球动作中，球拍侧上肢的腕、肘、肩协同运动是区分类别的核心线索。本文不引入 RGB、球轨迹或球拍检测，而是在二维骨架模态内显式构造上肢微轨迹 token，以提高对细粒度差异的敏感性。

### 2.3 Mamba-style 时序建模

Mamba 和状态空间模型为序列建模提供了高效选择。近期已有工作将 Mamba-style 模块用于骨架动作识别，并探索双向扫描、多方向扫描和 part-level 建模。本文不将这些单个模块作为新的组件贡献，而是将轻量 Mamba-style scan 作用于任务特定 strokelet token，使时序扫描的输入语义更贴近乒乓球击球微轨迹。

## 3. 数据集与评估协议

本文研究六类乒乓球击球动作识别。每个样本由击球中心附近的二维上半身骨架序列构成，输入记为：

```text
X in R^{T x V x C}
```

其中 `T=40`，`V=14`，`C=3`，分别表示时间步、上半身关键点数量以及 `(x, y, confidence)`。动作类别为：

| 类别编号 | 动作类别 |
|---:|---|
| 0 | backhand-block |
| 1 | backhand-flick |
| 2 | backhand-topspin |
| 3 | forehand-drive |
| 4 | forehand-flick |
| 5 | forehand-lob |

骨架协议采用 `upper_hips` 关节点集合，保留 nose、neck、双肩、双肘、双腕、左右髋以及眼耳关键点。左右髋不作为主要判别来源，而是提供躯干方向和身体中心参考。该设置减少下半身噪声，同时保留上肢击球动力链。

评估采用固定 video-level 验证划分，避免同一视频中的背景、运动员身份、拍摄视角或姿态估计偏差同时出现在训练集和验证集中。本文以 Macro-F1 为主指标，Accuracy 为辅助指标。

## 4. 方法：TT-PAMamba-v3-Strokelet-NoAttn

### 4.1 总体框架

TT-PAMamba-v3-Strokelet-NoAttn 的核心思想是先构造任务相关的上肢击球微轨迹表示，再进行轻量时序建模。模型流程如下：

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

### 4.2 上半身归一化与主导手臂估计

给定骨架序列，模型首先基于上半身参考点进行位置和尺度归一化，降低拍摄距离和人体位置差异。随后根据左右手腕在击球窗口内的累计运动估计 dominant arm。该估计不需要额外标注，能够让模型围绕更可能持拍的一侧构造 wrist-elbow-shoulder 动力链。

### 4.3 Strokelet Kinematic Representation

本文将击球窗口中的短时上肢微运动称为 strokelet。对每个时间步，模型围绕 dominant wrist、elbow、shoulder 构造以下特征：

- wrist、elbow、shoulder 相对躯干或肩部参考点的位置；
- wrist / elbow velocity；
- wrist speed delta；
- arm angle delta；
- local wrist curvature；
- 3-frame 与 5-frame wrist / elbow displacement；
- wrist、elbow、shoulder confidence。

这些特征将原始坐标中的运动几何显式化，使模型不必完全依赖深层网络从 noisy 2D pose 中自行发现基础运动关系。

### 4.4 弱残差双向 Mamba-style Scan

Strokelet token 经轻量 MLP encoder 映射到隐空间后，输入弱残差双向 Mamba-style scan。前向分支建模引拍到击球再到随挥的时间演化，后向分支从窗口末端补充反向上下文。两者输出平均后通过小初始化残差门控写回：

```text
H' = H + gamma * (BiScan(LN(H)) - LN(H))
```

其中 `gamma` 是可学习弱残差门控。该设计避免时序扫描在训练早期过强覆盖 strokelet 表示，适合小规模二维骨架数据。

### 4.5 Part-level 辅助分支与 Gated Mean Pooling

除主导上肢 strokelet 序列外，模型还构造 dominant arm、left arm、right arm、torso 和 shoulder reference 等 part token，用于补充身体朝向和整体上肢结构。最终时序聚合采用 gated mean pooling，而不使用额外 motion attention pooling。实验表明，额外注意力池化会降低验证 Macro-F1，可能原因是在 noisy 2D pose 和有限样本下，关键帧注意力容易放大错误关键点或偶发抖动。

## 5. 实验设置

所有模型使用相同的六类 `600ms/T40` 上半身骨架输入和相同固定验证划分。优化器采用 AdamW，学习率为 `1e-3`，weight decay 为 `1e-4`，batch size 为 `32`。训练过程中保存验证 Macro-F1 最优 checkpoint。

对比模型包括 TCN、ST-GCN、MST-GCN、TSkel-Mamba、TT-PAMamba-v1、TT-PAMamba-v2、TT-PAMamba-v4-PartQuery 以及本文主模型 TT-PAMamba-v3-Strokelet-NoAttn。

## 6. 实验结果与分析

### 6.1 主结果

| Model | Accuracy | Macro-F1 |
|---|---:|---:|
| TT-PAMamba-v3-Strokelet-NoAttn | 0.7740 | 0.7653 |
| TCN | 0.6627 | 0.6958 |
| TT-PAMamba-v4-PartQuery | 0.6167 | 0.6735 |
| TSkel-Mamba | 0.5799 | 0.6038 |
| ST-GCN | 0.5381 | 0.5802 |
| TT-PAMamba-v1 | 0.5430 | 0.5330 |
| MST-GCN | 0.5086 | 0.5169 |
| TT-PAMamba-v2 | 0.3956 | 0.3903 |

TT-PAMamba-v3-Strokelet-NoAttn 取得最高 Macro-F1，为 `0.7653`，相较 TCN 的 `0.6958` 提升 `0.0695`；Accuracy 为 `0.7740`，相较 TCN 的 `0.6627` 提升 `0.1113`。该结果说明，在质量控制的短时上半身骨架协议下，显式 strokelet 表示和轻量 Mamba-style scan 能够显著增强细粒度击球动作识别。

### 6.2 每类结果

TT-PAMamba-v3-Strokelet-NoAttn 的每类指标如下：

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| backhand-block | 0.8642 | 0.8434 | 0.8537 | 83 |
| backhand-flick | 0.8986 | 0.8267 | 0.8611 | 75 |
| backhand-topspin | 0.8000 | 0.9067 | 0.8500 | 75 |
| forehand-drive | 0.9524 | 0.4444 | 0.6061 | 45 |
| forehand-flick | 0.5673 | 0.6860 | 0.6211 | 86 |
| forehand-lob | 0.7660 | 0.8372 | 0.8000 | 43 |

模型在 backhand-block、backhand-flick、backhand-topspin 和 forehand-lob 上表现稳定，说明 strokelet token 对上肢动力链和短时轨迹具有较强表达能力。相对较弱的类别是 forehand-drive 和 forehand-flick，提示前手快速小动作之间仍存在局部混淆。

### 6.3 Motion Attention 消融

| Variant | Accuracy | Macro-F1 | Delta |
|---|---:|---:|---:|
| TT-PAMamba-v3-Strokelet-NoAttn | 0.7740 | 0.7653 | 0.0000 |
| + motion attention pooling | 0.7346 | 0.7225 | -0.0428 |

加入 motion attention pooling 后，Macro-F1 下降 `0.0428`。这表明当前任务并不需要更强的关键帧注意力机制；在姿态估计存在噪声且训练样本有限时，额外 attention 可能学习到偶发抖动或错误关键点，从而削弱泛化能力。本文因此采用更克制的 gated mean pooling 作为最终聚合方式。

## 7. 讨论

本文结果支持两个观察。第一，数据协议与骨架选择对细粒度乒乓球识别至关重要。上半身过滤和短时 hit-centered window 能够减少大量与击球类别无关的噪声。第二，模型结构并非越复杂越好。相比堆叠强注意力或多分支复杂融合，任务特定 strokelet tokenization 加轻量时序扫描更适合当前二维骨架数据规模。

需要注意的是，本文仍只使用二维人体骨架，不包含球、球拍、RGB 外观或深度信息。因此对于 forehand-drive 与 forehand-flick 等非常接近的前手小动作，模型仍可能缺少器械轨迹和球路上下文。未来可在保持骨架主模态的前提下，探索更稳健的类别边界损失或跨视频稳定性验证。

## 8. 结论

本文提出 TT-PAMamba-v3-Strokelet-NoAttn，一种面向细粒度乒乓球击球识别的上半身微轨迹 Mamba-style 网络。通过质量控制的六类 `600ms/T40` 上半身骨架协议、显式 strokelet 表示、弱残差双向 Mamba-style scan 和 part-level 辅助分支，模型取得 `0.7740` Accuracy 和 `0.7653` Macro-F1，超过 TCN baseline。消融结果进一步表明，额外 motion attention pooling 会降低性能，因此最终模型采用更稳定的 gated mean pooling。本文说明，在 noisy 2D pose 场景下，可靠骨架选择、任务特定运动表示和克制的时序建模是细粒度体育动作识别的关键。

## 参考文献

[1] Skeleton-based action recognition with graph convolutional networks.

[2] Temporal convolutional networks for action recognition.

[3] Mamba: Linear-Time Sequence Modeling with Selective State Spaces.

[4] Mamba-style skeleton action recognition studies on structured temporal scanning and part-level modeling.

[5] Fine-grained sports action recognition studies using pose sequences.
