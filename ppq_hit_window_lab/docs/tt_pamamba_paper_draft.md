# TT-PAMamba: 面向 2D 乒乓球骨架动作识别的相位感知持拍臂增强时序建模网络

> 论文初稿。本文中的数据集统计基于当前项目已生成的 `hit800ms_t48` manifest；最终实验指标需以完整训练日志替换表中“待填”项。

## 中文摘要

乒乓球击球动作具有持续时间短、类别差异细、手腕和肘肩动力链变化快等特点。对于只依赖单目 2D 骨架坐标的动作识别任务，固定帧数截取会在混合帧率视频中造成真实动作时长不一致，同时样本级随机划分会使同一视频中的相似动作同时出现在训练集和验证集，从而导致验证结果虚高。针对上述问题，本文提出一种面向乒乓球骨架动作识别的相位感知持拍臂增强网络 TT-PAMamba。首先，本文以人工标注击球帧为中心，按真实时间构建 `击球前400ms + 击球后400ms` 的动作窗口，并统一重采样为 `T=48` 的 2D 骨架序列，从数据层面消除 25/30/60 fps 视频之间的时间尺度差异。其次，模型从 2D 坐标内部构造速度、加速度、骨向量、骨长等运动学特征，显式增强快速挥拍轨迹信息。再次，模型根据左右手腕累计运动自动估计持拍臂，并在人体自然拓扑上叠加持拍臂动力链图和可学习图残差，使网络重点关注“手腕，肘，肩，躯干”的传力路径。最后，本文设计相位感知多尺度时序交互模块，通过手腕速度、肘部速度和臂部角度软定位击球关键相位，并结合关节级和部位级 Mamba-style 时序模块进行动作分类。实验设计采用 `video_id` 级 stratified group 划分，避免同一视频泄漏到训练和验证两侧。本文为小样本 2D 乒乓球动作识别提供了一套从数据构建、模型设计到防泄漏评估的完整方案。

**关键词**：乒乓球动作识别；2D 骨架；Mamba；相位感知；持拍臂拓扑；视频级划分

## Abstract

Table tennis stroke recognition is challenging because the discriminative motion is short, fast, and concentrated around the racket arm. When only monocular 2D skeletons are available, fixed-frame clipping can represent different real-time durations for videos with different frame rates, while sample-level validation splits can leak video-specific appearance and motion patterns. This paper presents TT-PAMamba, a phase-aware and dominant-arm-enhanced temporal modeling framework for 2D skeleton-based table tennis action recognition. We first construct hit-centered temporal windows using a real-time interval of 400 ms before and after the manually annotated hit frame, and resample each window to 48 skeleton steps. We then lift 2D joint coordinates into kinematic features including velocity, acceleration, bone vectors, and bone lengths. A dominant-arm-aware graph block reinforces the wrist, elbow, shoulder, and torso kinetic chain, while a phase-aware multi-scale temporal interaction module softly estimates the key hitting phase from wrist speed, elbow speed, and arm angle. Joint-level and part-level Mamba-style temporal blocks are used to model the resulting motion sequences. Experiments are designed with video-level stratified group splits to avoid inflated validation scores. The proposed framework provides a practical pipeline for fine-grained table tennis stroke classification from 2D pose sequences.

**Keywords**: table tennis stroke recognition; 2D skeleton; Mamba; phase-aware modeling; dominant-arm graph; group split

## 1. 引言

乒乓球运动中的击球动作通常发生在很短时间内，不同技术动作之间的差异往往集中在击球前后的腕部速度、肘肩夹角、躯干转动和随挥轨迹。例如，正手攻球、正手上旋、反手推挡、反手挑打在部分静态姿态上可能十分接近，但它们在击球前后的速度方向、发力链条和随挥幅度上存在细微差异。因此，乒乓球动作识别既是骨架动作识别问题，也是一个细粒度、短时序、强相位依赖的运动分析问题。

近年来，基于骨架的动作识别从 ST-GCN 的空间时间图卷积逐步发展到自适应图、通道级拓扑细化、热图体积建模以及状态空间模型等方向。ST-GCN 将人体关节表示为空间时间图，证明了骨架拓扑对动作识别的有效性。2s-AGCN 和 CTR-GCN 进一步引入自适应拓扑和通道级拓扑细化，缓解固定人体图难以表达复杂关节关系的问题。PoseC3D 则将 2D 姿态转为 3D heatmap volume，提高了对姿态噪声的鲁棒性。与此同时，Mamba 等状态空间序列模型在长序列建模中表现出较高效率，近期也开始被引入骨架动作识别。

然而，直接将通用骨架动作识别模型用于乒乓球动作仍存在三个问题。第一，乒乓球数据通常由不同来源视频构成，帧率可能不一致。若使用固定前后帧数截取样本，则 30 fps 视频和 60 fps 视频对应的真实动作时长不同，训练目标会混入时间尺度偏差。第二，击球动作的判别信息高度集中在持拍臂及其与躯干之间的动力链，普通人体图会平均对待全身关节，容易稀释关键区域。第三，击球动作具有明显相位结构，模型若只做全局平均池化，可能无法稳定关注击球关键阶段。

为此，本文提出 TT-PAMamba。本文贡献如下：

1. 提出基于真实时间的 hit-window 数据构建策略，将不同 FPS 视频统一到 `800ms/T=48` 的骨架时间网格，避免固定帧数带来的时间尺度不一致。
2. 设计 2D 运动学特征提升模块，在不引入额外模态的前提下，从 `(x,y,confidence)` 内部构造速度、加速度、骨向量和骨长特征。
3. 提出持拍臂感知图模块，根据左右手腕运动自动估计 dominant arm，并强化“手腕，肘，肩，躯干”的乒乓球发力链条。
4. 提出相位感知多尺度时序交互模块，利用手腕速度、肘部速度和臂部角度软定位击球相位，再结合关节级和部位级 Mamba-style 时序建模。
5. 采用 `video_id` 级 stratified group 评估协议，避免同一视频泄漏导致的虚高分数。

## 2. 相关工作

### 2.1 基于骨架的动作识别

ST-GCN 将骨架序列建模为空间时间图，并使用图卷积同时学习人体关节的空间依赖与时间动态。该方法奠定了基于人体拓扑进行动作识别的基本范式。随后，2s-AGCN 引入自适应图结构和 bone stream，使模型能够从数据中学习更适合动作分类的关节连接。CTR-GCN 进一步提出通道级拓扑细化，不同特征通道可学习不同关节关系。上述方法说明，人体拓扑并非静态先验即可完全表达，不同任务、不同动作和不同特征通道需要更灵活的图结构。

乒乓球动作具有明显的局部动力链特征。相较于通用动作数据集，乒乓球的关键判别区域更集中在持拍臂、躯干和下肢重心移动。因此，本文在固定人体骨架图基础上引入持拍臂增强图，而不是完全依赖自由学习的邻接矩阵。

### 2.2 2D 姿态乒乓球击球识别

已有研究表明，只使用 2D pose 进行乒乓球击球识别是可行的。Kulkarni 和 Shenoy 构建了包含 11 类基本击球动作的数据，并使用 2D 姿态和 TCN 进行击球分类，报告了较高的验证准确率。该工作也强调了姿态平滑对快速击球场景的重要性。本文与其不同之处在于：本文更关注混合来源视频下的时间窗口统一、视频级防泄漏评估，以及面向乒乓球动力链的模型结构设计。

### 2.3 Mamba 与骨架时序建模

Mamba 通过 selective state space modeling 提供线性时间序列建模能力，为长序列建模提供了 Transformer 之外的高效选择。近期 Simba、SkelMamba、TSkel-Mamba 等方法将 Mamba 或状态空间思想引入骨架动作识别，通常采用“空间模块提取关节关系，Mamba 或 SSM 模块建模时间动态”的组合方式。本文借鉴这一思路，但不将 `T x V` 直接展平为单一长序列，而是采用关节级时间扫描和部位级时间扫描，使 Mamba-style 模块沿真实时间轴建模，减少人体拓扑语义被破坏的风险。

## 3. 数据集构建与评估协议

### 3.1 原始数据

本文使用的数据来自项目 `ppq_tcn_dataset`。数据包含 7 类乒乓球击球动作，共 2957 个击球样本，覆盖 104 个已标注视频。每个样本由人工标注的击球帧生成，类别分布如下：

| 类别编号 | 动作类别 | 样本数 |
|---:|---|---:|
| 0 | backhand-block | 440 |
| 1 | backhand-flick | 384 |
| 2 | backhand-topspin | 400 |
| 3 | forehand-drive | 420 |
| 4 | forehand-flick | 433 |
| 5 | forehand-lob | 438 |
| 6 | forehand-topspin | 442 |

原始视频帧率并不统一，样本级 FPS 分布包括 25 fps、26 fps、29/30 fps 和 59/60 fps，其中 30 fps 附近样本占多数。旧数据使用固定前后帧数生成，大多数样本只有 10 或 11 帧。这种方式在混合 FPS 视频中会导致相同样本长度对应不同真实时间。

### 3.2 Hit-Window 时间窗口重构

给定人工标注击球帧 `f_hit` 和视频帧率 `r`，本文定义时间窗口：

`f_start = f_hit - 0.4r`

`f_end = f_hit + 0.4r`

然后在 `[f_start, f_end]` 上均匀采样 48 个时间点，并从窗口内真实视频帧缓存 OpenPose body 结果。若采样点落在两个真实帧之间，则对骨架坐标进行线性插值。最终每个样本表示为：

`X in R^{48 x 18 x 3}`

其中 18 表示 OpenPose body 关键点数量，3 表示 `(x,y,confidence)`。

当前 manifest 统计显示，`hit800ms_t48` 共包含 2957 个样本，其中 `boundary_clipped=22`，`nearby_hit_overlap=131`。在完整数据生成完成后，本文同时保留 full 与 clean 两个视图。full 视图保留所有可生成样本，clean 视图排除边界截断、姿态失败和严重低置信度样本。

### 3.3 防泄漏划分协议

同一视频中的击球动作通常具有相同的拍摄角度、运动员、背景和姿态估计误差模式。如果同一 `video_id` 同时出现在训练集和验证集，模型可能学习视频身份而非真实动作差异。因此，本文采用 `stratified_group` 划分，以 `video_id` 为 group key，并尽量保持类别比例。K 折评估采用 `stratified_group_kfold, n_splits=3`，原因是 `forehand-drive` 类别只有 3 个视频，若使用 5 折会出现某些折缺失该类别的问题。

## 4. 方法

### 4.1 总体结构

TT-PAMamba 的输入为 `X in R^{B x T x V x C}`，其中 `T=48`，`V=18`，`C=3`。整体流程如下：

1. Body-centric pose normalization
2. Kinematic feature lifting
3. Dominant-arm-aware graph block
4. Phase-aware multi-scale temporal interaction
5. Joint-level Mamba-style temporal modeling
6. Part-level Mamba-style temporal modeling
7. Frequency velocity branch
8. Feature fusion and classification

### 4.2 2D 姿态归一化

训练加载阶段对每帧骨架进行相对坐标归一化。根节点优先使用 neck，若 neck 不可靠则使用双肩均值，最后退化为有效关节均值。尺度优先使用肩宽、髋宽或躯干长度，若关键点不足则使用有效点 bbox 对角线。该归一化降低了人物远近、画面分辨率和站位偏移对模型的影响。

### 4.3 运动学特征提升

仅使用 2D 坐标时，深度、球拍和球轨迹信息缺失。本文从坐标内部构造运动学特征：

- position: `(x_t, y_t)`
- confidence: `c_t`
- velocity: `p_t - p_{t-1}`
- speed: `||p_t - p_{t-1}||`
- acceleration: `v_t - v_{t-1}`
- bone vector: `p_i - p_parent(i)`
- bone length: `||p_i - p_parent(i)||`

上述特征拼接为 11 维后，通过线性层映射到 `d_model` 维。该模块不会引入额外模态，但能增强快速挥拍的方向、速度和关节链信息。

### 4.4 持拍臂感知图模块

乒乓球击球的关键发力路径通常从手腕，经肘、肩传递到躯干。本文根据左右手腕累计速度自动估计 dominant arm：

`arm = argmax(sum_t ||v_right_wrist,t||, sum_t ||v_left_wrist,t||)`

然后构造复合图：

`A = A_body + alpha A_dom + beta A_learn`

其中 `A_body` 是人体自然骨架图，`A_dom` 是持拍臂动力链图，`A_learn` 是可学习图残差。该模块既保留人体结构先验，又允许模型对乒乓球特定关节关系进行适配。

### 4.5 相位感知多尺度时序交互

乒乓球击球可粗略分为准备、引拍、击球、随挥阶段。不同类别的差异往往集中在击球附近，而非整段动作均匀分布。本文使用手腕速度、肘部速度和臂部角度估计每帧属于关键击球相位的概率：

`q_t = softmax(MLP([wrist_speed_t, elbow_speed_t, arm_angle_t]))`

软击球中心定义为：

`t_hit = sum_t q_t t`

再构造相位编码：

`phi_t = [t/T, t/T - t_hit, |t/T - t_hit|]`

相位编码被映射到特征维度后加到骨架特征上。随后，多尺度时间卷积将通道分为三组，分别使用 temporal kernel 为 1、3、7 的卷积捕获局部瞬时变化和较宽的短时运动趋势。

### 4.6 关节级与部位级 Mamba-style 时间建模

本文不将 `T x V` 展平成一条长序列，而是采用两级时间扫描：

- 关节级：每个关节独立形成长度为 `T` 的时间序列。
- 部位级：将 dominant arm、torso、legs、right arm、left arm、whole body 聚合成部位 token，再沿时间建模。

当前实现采用轻量 Mamba-style temporal block：LayerNorm 后线性投影为主分支和门控分支，主分支经过 depth-wise temporal convolution，随后使用 SiLU 与 sigmoid gate 融合，并通过输出投影和残差连接返回。该结构保留了 Mamba/SSM 风格的高效时序混合思想，同时避免在小数据集上引入过重依赖。

### 4.7 频域速度分支

为补充快速挥拍节奏信息，本文对肩、肘、腕相关关键点的速度范数序列做 `rFFT`，保留前若干频率 bin，经 MLP 得到频域特征。最终分类头融合关节级池化特征、部位级池化特征和频域速度特征：

`z = concat(z_joint, z_part, z_freq)`

`y = FC(GELU(FC(z)))`

## 5. 实验设置

### 5.1 数据设置

主要训练数据为 `hit800ms_t48_clean`，并使用 `hit800ms_t48_full` 做数据量上限对照。旧 10/11 帧数据作为 legacy baseline。

| 数据版本 | 时间窗口 | 序列长度 | 说明 |
|---|---:|---:|---|
| legacy_10f | 约击球前5帧，后4帧 | 10/11 | 原始短窗口 |
| hit800ms_t48_full | 800ms | 48 | 保留所有可生成样本 |
| hit800ms_t48_clean | 800ms | 48 | 排除严重质量问题样本 |

### 5.2 对比模型

本文建议至少比较以下模型：

| 模型 | 输入 | 目的 |
|---|---|---|
| TCN | 2D skeleton | 轻量时序 baseline |
| ST-GCN | 2D skeleton | 固定人体图 baseline |
| MST-GCN | 2D skeleton | 多尺度图卷积 baseline |
| TSkel-Mamba style | 2D skeleton | Mamba-style 时序 baseline |
| TT-PAMamba | 2D skeleton | 本文方法 |

### 5.3 评价指标

本文主要报告 Accuracy 和 Macro-F1。由于类别数量相近但视频数量不均衡，Macro-F1 比 Accuracy 更能反映各类别平均表现。同时报告每类 recall、混淆矩阵和 best epoch。

## 6. 实验结果

### 6.1 主结果

| 数据版本 | 模型 | Split | Accuracy | Macro-F1 |
|---|---|---|---:|---:|
| legacy_10f | MST-GCN | stratified_group | 待填 | 待填 |
| hit800ms_t48_clean | TCN | stratified_group | 待填 | 待填 |
| hit800ms_t48_clean | MST-GCN | stratified_group | 待填 | 待填 |
| hit800ms_t48_clean | TT-PAMamba | stratified_group | 待填 | 待填 |
| hit800ms_t48_full | TT-PAMamba | stratified_group | 待填 | 待填 |

预期分析重点不是单纯追求最高数值，而是验证三件事：

1. hit-window 时间统一是否优于 legacy 10/11 帧窗口。
2. 视频级划分下 TT-PAMamba 是否优于 TCN/ST-GCN/MST-GCN。
3. full 与 clean 的差异是否说明质量标记对训练有实际影响。

### 6.2 消融实验

| 版本 | Kinematic | Dominant Graph | Phase MTI | Part Mamba | Frequency | Macro-F1 |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 否 | 否 | 否 | 否 | 否 | 待填 |
| + kinematic | 是 | 否 | 否 | 否 | 否 | 待填 |
| + dominant graph | 是 | 是 | 否 | 否 | 否 | 待填 |
| + phase MTI | 是 | 是 | 是 | 否 | 否 | 待填 |
| + part-level scan | 是 | 是 | 是 | 是 | 否 | 待填 |
| full TT-PAMamba | 是 | 是 | 是 | 是 | 是 | 待填 |

### 6.3 数据策略消融

| 数据窗口 | T | 是否按真实时间 | Macro-F1 |
|---|---:|---:|---:|
| fixed 10/11 frames | 48 padding | 否 | 待填 |
| 600ms | 40 | 是 | 待填 |
| 800ms | 48 | 是 | 待填 |
| 1000ms | 64 | 是 | 待填 |

若 1000ms 窗口效果下降，可能说明相邻击球污染增加；若 600ms 效果下降，可能说明引拍和随挥信息不足。

## 7. 讨论

TT-PAMamba 的核心思想是把乒乓球的领域结构融入骨架时序建模。与通用骨架动作识别不同，乒乓球动作高度依赖击球相位和持拍臂动力链。本文将数据层的 hit-window 时间对齐、模型层的 dominant-arm topology、相位层的 PA-MTI 和时间层的 Mamba-style scan 组合起来，使模型更贴近乒乓球技术动作的形成过程。

同时，本文并不声称 2D 骨架可以完全替代球拍、球轨迹或 3D 姿态。2D 姿态会受到遮挡、运动模糊、左右关节误检和摄像机视角影响。因此，本文在数据构建中保留质量标记，并在模型中使用 confidence、运动学特征和频域分支缓解噪声。后续若引入球轨迹或 RGB teacher，可进一步提升模型对击球瞬间的定位和类别区分能力。

## 8. 结论

本文提出 TT-PAMamba，一种面向 2D 乒乓球骨架动作识别的相位感知持拍臂增强网络。本文首先指出固定帧数截取在混合 FPS 视频中会造成真实动作时长不一致，并提出基于击球帧的 `800ms/T=48` 时间窗口重构策略。随后，本文从 2D 骨架内部构造运动学特征，引入持拍臂感知图、相位感知多尺度时序交互、关节级和部位级 Mamba-style 时序建模以及频域速度分支。评估协议采用 `video_id` 级分组划分，以避免视频泄漏导致的虚高结果。该方法为小样本、细粒度、快速运动场景下的 2D 骨架动作识别提供了可解释且可扩展的方案。

## 参考文献

[1] S. Yan, Y. Xiong, and D. Lin. Spatial Temporal Graph Convolutional Networks for Skeleton-Based Action Recognition. AAAI, 2018. https://arxiv.org/abs/1801.07455

[2] L. Shi, Y. Zhang, J. Cheng, and H. Lu. Two-Stream Adaptive Graph Convolutional Networks for Skeleton-Based Action Recognition. CVPR, 2019. https://arxiv.org/abs/1805.07694

[3] Y. Chen, Z. Zhang, C. Yuan, B. Li, Y. Deng, and W. Hu. Channel-wise Topology Refinement Graph Convolution for Skeleton-Based Action Recognition. ICCV, 2021. https://arxiv.org/abs/2107.12213

[4] H. Duan, Y. Zhao, K. Chen, D. Lin, and B. Dai. Revisiting Skeleton-based Action Recognition. CVPR, 2022. https://arxiv.org/abs/2104.13586

[5] K. M. Kulkarni and S. Shenoy. Table Tennis Stroke Recognition Using Two-Dimensional Human Pose Estimation. CVPR Workshops, 2021. https://openaccess.thecvf.com/content/CVPR2021W/CVSports/html/Kulkarni_Table_Tennis_Stroke_Recognition_Using_Two-Dimensional_Human_Pose_Estimation_CVPRW_2021_paper.html

[6] A. Gu and T. Dao. Mamba: Linear-Time Sequence Modeling with Selective State Spaces. arXiv:2312.00752, 2023. https://arxiv.org/abs/2312.00752

[7] S. Chaudhuri and S. Bhattacharya. Simba: Mamba augmented U-ShiftGCN for Skeletal Action Recognition in Videos. arXiv:2404.07645, 2024. https://arxiv.org/abs/2404.07645

[8] N. Martinel, M. Serrao, and C. Micheloni. SkelMamba: A State Space Model for Efficient Skeleton Action Recognition of Neurological Disorders. arXiv:2411.19544, 2024. https://arxiv.org/abs/2411.19544

[9] Y. Liu, J. Liu, H. Zhang, D. Xu, H. Rahmani, M. Bennamoun, and Q. Ke. TSkel-Mamba: Temporal Dynamic Modeling via State Space Model for Human Skeleton-based Action Recognition. arXiv:2512.11503, 2025. https://arxiv.org/abs/2512.11503

## 附录 A：模型实现对应关系

| 论文模块 | 当前代码位置 |
|---|---|
| Kinematic feature lifting | `src/action_models.py::KinematicFeatureLifting` |
| Dominant-arm detection | `src/action_models.py::_dominant_arm_from_motion` |
| Dominant-arm graph | `src/action_models.py::DominantArmGraphBlock` |
| Phase-aware MTI | `src/action_models.py::PhaseAwareMTI` |
| Mamba-style temporal block | `src/action_models.py::MambaTemporalBlock` |
| Frequency branch | `src/action_models.py::FrequencyVelocityBranch` |
| TT-PAMamba classifier | `src/action_models.py::TTPAMambaClassifier` |
