# 面向细粒度乒乓球击球识别的上半身微轨迹 Strokelet Mamba 网络

## 摘要

基于单目 2D 骨架的乒乓球击球动作识别具有明显的细粒度和短时序特征。不同击球类别之间的判别差异往往集中在击球瞬间附近的腕、肘、肩协同运动，而自动姿态估计得到的下半身关键点在真实乒乓球视频中常受到遮挡、画面截断、多人体干扰和姿态估计抖动影响。直接使用全身骨架不仅会引入不稳定噪声，还可能稀释上肢击球轨迹中的判别信息。针对上述问题，本文构建了一套面向细粒度乒乓球击球识别的质量控制 hit-centered upper-body skeleton protocol，并固定采用击球中心 `600ms/T40` 的短时窗口，以更聚焦地建模击球关键阶段。进一步地，本文提出 TT-PAMamba-v3-Strokelet，一种面向上肢微轨迹建模的轻量 Mamba-style 时序网络。该方法显式构造 wrist-elbow-shoulder 上肢 strokelet 表示，编码相对轨迹、腕肘速度、速度变化、臂角变化、局部曲率以及 3/5 帧微运动描述子，并通过弱残差双向 Mamba-style scan 捕捉击球窗口内的短时动态演化。实验表明，在 6 类 `600ms/T40` 上半身骨架设置下，TT-PAMamba-v3-Strokelet 取得 `0.6732` Accuracy 和 `0.7012` Macro-F1，小幅超过 TCN baseline 的 `0.6627` Accuracy 和 `0.6958` Macro-F1。结果说明，面向任务的上肢微轨迹表示能够在保持轻量化的同时增强细粒度击球动作识别能力。

**关键词**：乒乓球动作识别；2D 骨架；上半身关键点；Strokelet；Mamba；细粒度识别

## 1. 引言

乒乓球击球动作通常发生在极短时间内。对于基于骨架序列的动作识别模型而言，真正具有判别性的线索并不均匀分布在整个视频片段中，而是高度集中在击球前后的短时窗口内。尤其在细粒度击球类别之间，静态姿态往往非常接近，类别差异主要体现在腕部速度方向、肘部跟随方式、肩肘腕动力链、挥拍弧线以及击球后随挥趋势等动态线索中。因此，乒乓球击球识别不仅是普通的人体动作分类问题，更是一个短时、局部、强上肢依赖的细粒度运动分析问题。

现有骨架动作识别方法多针对通用动作数据集设计。这类数据集通常包含大幅度全身动作，例如行走、坐下、跳跃、挥手等，其类别差异可以由全身关节结构和较长时间范围内的运动模式共同决定。然而，在真实乒乓球场景中，下半身关键点常常并不可靠。一方面，球桌、画面边界和运动员站位会导致膝盖、脚踝等点频繁遮挡或截断；另一方面，击球类别本身更依赖上肢击球轨迹而非腿部细节。若直接将噪声较强的下半身点输入模型，模型可能学习到与场景、站位或姿态估计误差相关的伪特征，从而削弱对真实击球动作差异的建模。

另一个关键问题是时间窗口定义。若使用固定帧数截取样本，不同帧率视频对应的真实时间长度并不一致；若窗口过长，模型会接收更多非击球动作、相邻击球或随挥噪声；若窗口过短，又可能缺少引拍和击球后的必要动态上下文。基于前期数据质量分析，本文固定采用击球中心 `600ms/T40` 的上半身骨架序列作为主协议，使模型重点关注击球关键阶段，同时保留足够的短时运动演化信息。

在模型设计上，轻量 TCN 在短时骨架序列上表现稳定，说明局部时序模式对该任务非常重要。然而，普通卷积时序建模通常隐式学习运动模式，缺少对乒乓球上肢击球微轨迹的显式表达。复杂图结构或多分支 Mamba 模块虽然具有更强建模能力，但在小规模 2D pose 数据上容易过拟合或放大姿态估计噪声。基于这一观察，本文不将创新重点放在“使用 Mamba”本身，而是提出面向乒乓球任务的 Strokelet Kinematic Representation：在进入时序扫描前，显式构造腕、肘、肩之间的短时微轨迹 token，再使用轻量 Mamba-style 模块建模这些 strokelet token 的时间演化。

本文的主要贡献如下：

1. 构建面向细粒度乒乓球击球识别的质量控制上半身骨架协议，统一采用 hit-centered `600ms/T40` 窗口，并在 video-level split 下进行评估，减少姿态噪声和视频泄漏对实验结论的影响。
2. 提出 Strokelet Kinematic Representation，显式编码 wrist-elbow-shoulder 上肢微轨迹、速度、速度变化、臂角变化、局部曲率和 3/5 帧微运动描述子，使模型在输入层面获得更贴近击球动作机理的短时运动 token。
3. 设计 TT-PAMamba-v3-Strokelet，通过弱残差双向 Mamba-style scan 建模 strokelet 序列，并引入轻量 part-level 辅助分支聚合 dominant arm、torso 和 whole-body 上半身结构信息，在 6 类 `600ms/T40` 任务上取得最优 Macro-F1。

## 2. 相关工作

### 2.1 基于骨架的动作识别

基于骨架的动作识别通常将人体关键点序列表示为时空结构。ST-GCN 将人体骨架建模为时空图，通过图卷积同时捕捉空间拓扑和时间动态，奠定了骨架动作识别的基本范式。后续方法进一步引入自适应图、通道级拓扑细化、多尺度时间建模和热图体积表示，以增强模型对复杂动作模式的表达能力。这些方法在通用动作数据集上取得了良好效果，但它们通常假设全身关键点相对可靠，并不一定适合下半身点噪声较强、判别区域高度集中于上肢的乒乓球击球场景。

### 2.2 细粒度体育动作识别

细粒度体育动作识别需要区分类间差异极小的技术动作。与通用动作分类相比，体育动作识别更依赖领域结构，例如击球阶段、身体局部动力链和器械相关轨迹。在乒乓球场景中，不同击球动作可能具有相似的准备姿态和身体朝向，但在击球瞬间附近的手腕轨迹、肘部跟随和肩部转动上存在细微差异。因此，单纯依靠全局池化或普通时序卷积可能无法充分突出这些关键微运动。本文从任务结构出发，将短时上肢微轨迹显式构造成 strokelet token，以增强模型对细粒度差异的敏感性。

### 2.3 Mamba 与骨架时序建模

Mamba 和状态空间模型为长序列建模提供了不同于 Transformer 的高效选择。近期已有工作尝试将 Mamba 或 Mamba-style 模块引入骨架动作识别，通过时间扫描建模关节序列动态。双向扫描、多方向扫描和 part-level scan 也已在相关研究中出现。因此，本文不将 Mamba 或 part-level scan 本身作为新的单点组件贡献。本文的重点在于：针对乒乓球击球识别，将 Mamba-style 时序建模作用于显式构造的上肢 strokelet token，使序列扫描在输入语义上更贴近击球微轨迹，而不是直接对原始关节坐标或展平后的 `T x V` 序列进行建模。

## 3. 数据集与评估协议

### 3.1 任务定义

本文研究 6 类乒乓球击球动作识别。每个样本由击球中心附近的 2D 上半身骨架序列构成，目标是仅根据骨架坐标和置信度预测击球类别。输入序列记为：

```text
X in R^{T x V x C}
```

其中 `T=40`，`V=14`，`C=3`，分别表示时间步、上半身关键点数和 `(x, y, confidence)`。本文采用 OpenPose body 关键点中的 nose、neck、双肩、双肘、双腕、左右髋以及眼耳等头部关键点，去除膝盖、脚踝等不稳定下半身点。6 个动作类别为：

| 类别编号 | 动作类别 |
|---:|---|
| 0 | backhand-block |
| 1 | backhand-flick |
| 2 | backhand-topspin |
| 3 | forehand-drive |
| 4 | forehand-flick |
| 5 | forehand-lob |

### 3.2 上半身骨架协议

真实乒乓球视频中的下半身关键点常出现缺失、抖动或误检。本文采用 `upper_hips` 关节点集合，保留上肢、头颈和双髋参考点。双髋并不作为主要判别来源，而是用于提供躯干方向和身体中心参考。该选择在保留击球动力链信息的同时，减少了下半身噪声对模型训练的干扰。

所有样本采用 hit-centered temporal window。给定人工标注或质检修正后的击球中心时刻，本文取中心前后共 `600ms` 的骨架片段，并统一重采样为 `T=40`。这种短窗口设计有两个目的：第一，聚焦击球阶段附近的高判别运动；第二，减少长窗口中相邻击球、无关移动和随挥尾段对分类结果的干扰。

### 3.3 评估协议

为了避免同一视频中的相似背景、运动员身份、拍摄视角和姿态估计误差同时出现在训练集和验证集，本文采用 video-level split。所有固定验证实验使用相同验证视频划分，并报告 Accuracy 与 Macro-F1。考虑到类别样本数和类别难度并不完全一致，本文以 Macro-F1 作为主要指标，Accuracy 作为辅助指标。

## 4. 方法：TT-PAMamba-v3-Strokelet

### 4.1 总体框架

TT-PAMamba-v3-Strokelet 的核心思想是先构造任务相关的上肢击球微轨迹表示，再进行轻量时序建模。给定输入骨架序列，模型首先进行 body-centric normalization，将人体位置和尺度差异归一化；随后根据左右手腕累计运动估计 dominant arm，并围绕 dominant wrist、elbow、shoulder 构造 strokelet token。接着，轻量 strokelet encoder 将这些手工结构化的运动描述映射到隐空间，弱残差双向 Mamba-style scan 沿时间维建模 strokelet 序列，最后结合 part-level 辅助分支和 gated temporal pooling 输出分类结果。

整体流程如下：

```text
Upper-body 2D skeleton
-> pose normalization
-> dominant-arm estimation
-> strokelet kinematic tokenization
-> strokelet encoder
-> weak residual bidirectional Mamba-style scan
-> auxiliary part-level scan
-> gated temporal pooling
-> classifier
```

### 4.2 姿态归一化

由于不同视频存在人物位置、画面尺度和拍摄距离差异，本文首先对 2D skeleton 进行归一化。根节点优先采用 neck；若 neck 置信度不足，则使用双肩中心或有效关键点均值作为替代。尺度因子优先采用肩宽、躯干长度或有效关键点包围框尺度。归一化后的坐标可以降低画面分辨率、人物远近和站位偏移对模型的影响。

### 4.3 Dominant Arm 估计

乒乓球击球动作通常由持拍侧上肢主导。本文根据左右手腕在窗口内的累计速度估计 dominant arm：

```text
arm = argmax(sum_t ||v_right_wrist,t||, sum_t ||v_left_wrist,t||)
```

得到 dominant arm 后，模型围绕 dominant wrist、dominant elbow 和 dominant shoulder 构造主导上肢微轨迹。非主导手臂、躯干和整体上半身仍通过辅助 part-level 分支保留，用于提供身体方向和动作姿态上下文。

### 4.4 Strokelet Kinematic Representation

本文将击球窗口中的短时上肢微运动称为 strokelet。与直接输入原始关节坐标不同，strokelet 表示显式编码上肢动力链中的相对运动和局部几何变化。对每个时间步，模型构造以下特征：

- dominant wrist、elbow、shoulder 的相对轨迹；
- wrist velocity 与 elbow velocity；
- wrist speed 及其时间差分；
- shoulder-elbow-wrist arm angle 及其时间差分；
- wrist 轨迹局部 curvature；
- 3-frame 和 5-frame micro-motion displacement；
- dominant wrist 与 non-dominant wrist 的相对关系；
- torso reference 与 whole upper-body summary。

其中，腕速定义为：

```text
s_t^w = ||p_t^w - p_{t-1}^w||_2
```

臂角通过 shoulder-elbow 与 wrist-elbow 两个向量的夹角计算：

```text
theta_t = arccos( <u_t, v_t> / (||u_t||_2 ||v_t||_2 + eps) )
```

局部曲率用于描述腕部轨迹方向变化：

```text
kappa_t = ||p_{t+1}^w - 2p_t^w + p_{t-1}^w||_2
```

3/5 帧微运动描述子分别刻画极短时间尺度和稍长短时尺度上的位移变化，使模型能够同时感知瞬时击球和局部挥拍趋势。

### 4.5 Strokelet Encoder

构造出的 strokelet 特征首先经过 LayerNorm 和两层轻量 MLP 映射到 `d_model` 维隐空间。该 encoder 的作用不是替代时序建模，而是将不同量纲的几何、速度和角度信息投影到统一语义空间。与堆叠复杂图结构相比，这种显式 tokenization 更适合小规模 2D pose 数据，因为它把领域先验放在输入描述层，而不是依赖深层网络从噪声坐标中自行学习。

### 4.6 弱残差双向 Mamba-style Scan

为了建模击球窗口内前后时序依赖，本文采用双向 Mamba-style scan。前向分支沿时间顺序建模引拍到击球再到随挥的过程，后向分支从窗口末端反向扫描，补充对随挥状态和击球前状态之间关系的建模。两者输出取平均后，通过小初始化残差门控写回 strokelet token：

```text
H' = H + gamma * (Scan_bi(LN(H)) - LN(H))
```

其中 `gamma` 是弱残差门控参数。该设计避免时序扫描在训练早期过强地覆盖 strokelet encoder 的局部运动表示，也降低小数据集中过拟合风险。本文只将其描述为 Mamba-style temporal scan，不宣称其为全新状态空间模型。

### 4.7 Part-Level 辅助分支与池化

除主导上肢 strokelet 序列外，本文还构造轻量 part token，包括 dominant arm、non-dominant arm、torso 和 whole upper-body。part-level 分支用于补充身体朝向和整体动作姿态。最终特征通过 gated mean pooling 和弱 motion attention pooling 汇聚。注意力门控初始化为较小值，使模型优先保持稳定均值池化，再逐步学习关键帧加权。

## 5. 实验设置

### 5.1 对比模型

本文比较以下模型：

| 模型 | 说明 |
|---|---|
| TCN | 轻量时序卷积 baseline |
| ST-GCN | 固定人体拓扑图卷积 baseline |
| MST-GCN | 多尺度图卷积 baseline |
| TSkel-Mamba | Mamba-style 骨架时序 baseline |
| TT-PAMamba-v1 | 早期 phase-aware TT-PAMamba 版本 |
| TT-PAMamba-v2 | 更复杂的 graph/phase/part/frequency 组合版本 |
| TT-PAMamba-v4-PartQuery | 轨迹感知 part-query 扩展模型 |
| TT-PAMamba-v3-Strokelet | 本文主模型 |

所有模型均使用相同的 `600ms/T40` 上半身骨架输入和相同验证划分。优化器采用 AdamW，学习率为 `1e-3`，weight decay 为 `1e-4`，batch size 为 `32`。训练过程中保存验证 Macro-F1 最优的 checkpoint。

### 5.2 指标

本文报告 Accuracy 和 Macro-F1。Accuracy 衡量总体预测正确率；Macro-F1 对每个类别等权平均，更能反映细粒度类别上的均衡表现。由于乒乓球动作类别难度不一致，本文以 Macro-F1 作为主要排序指标。

## 6. 实验结果与分析

### 6.1 主结果

| Model | Accuracy | Macro-F1 |
|---|---:|---:|
| TT-PAMamba-v3-Strokelet | 0.6732 | 0.7012 |
| TCN | 0.6627 | 0.6958 |
| TT-PAMamba-v4-PartQuery | 0.6167 | 0.6735 |
| TSkel-Mamba | 0.5799 | 0.6038 |
| ST-GCN | 0.5381 | 0.5802 |
| TT-PAMamba-v1 | 0.5430 | 0.5330 |
| MST-GCN | 0.5086 | 0.5169 |
| TT-PAMamba-v2 | 0.3956 | 0.3903 |

TT-PAMamba-v3-Strokelet 取得最高 Macro-F1，为 `0.7012`，相较 TCN 的 `0.6958` 小幅提升 `0.0054`；Accuracy 为 `0.6732`，相较 TCN 的 `0.6627` 提升 `0.0105`。这一结果说明，在短时上半身骨架协议下，TCN 仍然是非常强的 baseline，但显式 strokelet 表示和轻量 Mamba-style scan 能进一步提升类别均衡性能。

值得注意的是，TT-PAMamba-v4-PartQuery 虽然在模型叙事上更强调 query-based phase aggregation 和 prototype classifier，但其整体结果低于 v3。这表明在当前数据规模和 2D pose 噪声水平下，更复杂的聚合结构并不必然带来更好泛化。相比之下，v3 将归纳偏置集中在输入侧 strokelet tokenization，并保持时序建模轻量克制，因此更适合当前任务。

### 6.2 TT-PAMamba 系列对比

| Model | Accuracy | Macro-F1 |
|---|---:|---:|
| TT-PAMamba-v3-Strokelet | 0.6732 | 0.7012 |
| TT-PAMamba-v4-PartQuery | 0.6167 | 0.6735 |
| TT-PAMamba-v1 | 0.5430 | 0.5330 |
| TT-PAMamba-v2 | 0.3956 | 0.3903 |

TT-PAMamba-v3-Strokelet 是当前 TT-PAMamba 系列中表现最好的版本。v1 说明 phase-aware 设计具有一定潜力，但表达能力有限；v2 试图引入更多 graph、phase、part 和 frequency 分支，但复杂组合在小规模 noisy 2D pose 数据上不稳定；v4 引入 part-query 和 prototype classifier，但其整体收益不如 v3 稳定。该对比支持本文的设计选择：在当前任务中，优先构造任务特定的上肢微轨迹 token，比简单堆叠复杂模块更有效。

### 6.3 每类表现

TT-PAMamba-v3-Strokelet 的每类指标如下：

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| backhand-block | 0.9545 | 0.7590 | 0.8456 | 83 |
| backhand-flick | 0.7234 | 0.9067 | 0.8047 | 75 |
| backhand-topspin | 0.6984 | 0.5867 | 0.6377 | 75 |
| forehand-drive | 0.7069 | 0.9111 | 0.7961 | 45 |
| forehand-flick | 0.8511 | 0.4651 | 0.6015 | 86 |
| forehand-lob | 0.6923 | 0.4186 | 0.5217 | 43 |

模型在 backhand-block、backhand-flick 和 forehand-drive 上表现较好，说明 strokelet token 对短时击球方向和上肢动力链具有较强表达能力。相对较弱的类别是 forehand-lob 和 forehand-flick。forehand-lob 的召回率较低，可能是因为该类动作通常具有更高弧线和更慢节奏，仅依赖 2D 上肢骨架时难以充分捕捉球拍和球轨迹信息。forehand-flick 的召回率较低，则说明近台快速小动作仍容易与其他前手动作混淆。

## 7. 消融与讨论

### 7.1 为什么 Strokelet 有效

TCN 的强表现说明局部时序模式非常重要，但普通卷积需要从原始坐标中隐式学习速度、角度和曲率等信息。Strokelet representation 将这些对击球识别有直接意义的运动学线索显式输入模型，使后续时序模块可以更专注于动态模式组合，而不是从噪声坐标中重新发现基础几何关系。这种设计尤其适合小规模细粒度运动数据。

### 7.2 为什么复杂模型不一定更强

TT-PAMamba-v2 和 v4 的结果表明，更多模块并不必然带来更好性能。对于 2D skeleton，速度、角度和图结构都可能受到姿态估计误差影响。如果 graph injection、phase prior 或 query aggregation 过强，模型可能放大错误关键点的影响。v3 使用弱残差扫描和小初始化注意力门控，让模型在稳定局部表示基础上逐步学习时序关系，因此泛化更稳。

### 7.3 当前限制

本文只使用 2D 骨架，不使用 RGB、球轨迹、球拍轨迹或深度信息。因此，对于依赖球拍角度、击球点高度和球飞行轨迹的类别，模型仍可能遇到上限。其次，当前数据规模仍然有限，复杂模型容易过拟合。未来可以考虑引入更大规模的质检骨架数据，或使用 RGB teacher / ball trajectory 作为训练阶段辅助信号，但在推理阶段仍保持 skeleton-only。

## 8. 结论

本文提出 TT-PAMamba-v3-Strokelet，一种面向细粒度乒乓球击球识别的上半身微轨迹 Mamba-style 网络。针对真实 2D 姿态数据中下半身关键点不稳定和击球动作短时集中的问题，本文固定采用质量控制的 `600ms/T40` 上半身骨架协议，并显式构造 wrist-elbow-shoulder strokelet token。通过弱残差双向 Mamba-style scan 和轻量 part-level 辅助分支，模型在 6 类乒乓球击球识别任务上取得 `0.7012` Macro-F1，小幅超过 TCN baseline。实验结果表明，面向任务的上肢微轨迹表示比盲目堆叠复杂时序模块更适合当前小规模 2D 骨架细粒度运动识别场景。

## 参考文献

[1] S. Yan, Y. Xiong, and D. Lin. Spatial Temporal Graph Convolutional Networks for Skeleton-Based Action Recognition. AAAI, 2018.

[2] L. Shi, Y. Zhang, J. Cheng, and H. Lu. Two-Stream Adaptive Graph Convolutional Networks for Skeleton-Based Action Recognition. CVPR, 2019.

[3] Y. Chen, Z. Zhang, C. Yuan, B. Li, Y. Deng, and W. Hu. Channel-wise Topology Refinement Graph Convolution for Skeleton-Based Action Recognition. ICCV, 2021.

[4] H. Duan, Y. Zhao, K. Chen, D. Lin, and B. Dai. Revisiting Skeleton-based Action Recognition. CVPR, 2022.

[5] K. M. Kulkarni and S. Shenoy. Table Tennis Stroke Recognition Using Two-Dimensional Human Pose Estimation. CVPR Workshops, 2021.

[6] A. Gu and T. Dao. Mamba: Linear-Time Sequence Modeling with Selective State Spaces. arXiv:2312.00752, 2023.

[7] S. Chaudhuri and S. Bhattacharya. Simba: Mamba augmented U-ShiftGCN for Skeletal Action Recognition in Videos. arXiv, 2024.

[8] Recent Mamba-style skeleton recognition studies on structured temporal scanning and part-level sequence modeling.

## 附录 A：当前实验配置

| 项目 | 设置 |
|---|---|
| 输入模态 | 2D skeleton only |
| 骨架集合 | `upper_hips` |
| 时间窗口 | `600ms/T40` |
| 优化器 | AdamW |
| 学习率 | `1e-3` |
| Weight decay | `1e-4` |
| Batch size | `32` |
| 主指标 | Macro-F1 |
| 主模型 | `TT-PAMamba-v3-Strokelet` |
