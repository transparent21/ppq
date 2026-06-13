# TT-PAMamba: 面向 2D 乒乓球骨架动作识别的 QC Hit-Window 基准与相位感知时序建模

> 论文修订稿，基于 2026-06-09 完成的 QC-600 focus 实验结果。本文所有数值来自 `ppq_hit_window_lab/artifacts/qc_600_focus_reports`。

## 中文摘要

乒乓球击球动作具有持续时间短、类别差异细微、关键判别信息集中在击球瞬间附近等特点。对于仅依赖单目 2D 人体骨架的动作识别任务，数据质量、击球窗口定义和视频级评估协议会显著影响结果可靠性。本文围绕细粒度乒乓球动作识别构建了一个经过人工质检的 hit-window skeleton benchmark，并系统分析不同时间窗口和时序模型的表现。我们以人工标注击球帧为中心生成 800ms/T48 骨架窗口，删除质检中标记为不可用的动作和问题视频，并对选错人、跳到别人、非击球者等样本进行人工点选修复，最终得到 2607 个样本、96 个视频、7 个类别的 QC 数据集。基于该数据集，我们进一步构建中央 600ms/T40 窗口和 T64 时间分辨率控制集，并采用固定验证视频与 3-fold video-level stratified group 协议避免同视频泄漏。实验表明，轻量 TCN 在 QC 数据上是非常强的 baseline，在 800ms/T48 固定验证中达到 0.6512 Macro-F1；TT-PAMamba-v1 在 600ms/T40 主表中取得 0.6038 Macro-F1，超过同窗口 TCN 的 0.5856，显示相位感知和持拍臂建模具有潜力。然而，TT-PAMamba-v2 的全量模块组合并未稳定提升；消融显示 phase prior 是最有效组件，而运动学和图增强的强注入容易受到 2D pose 噪声影响。本文的主要贡献不只是提出模型，还在于建立了可复现的 QC 数据协议、视频级评估流程和面向失败消融的模型改进方向。

**关键词**：乒乓球动作识别；2D 骨架；hit-window；质量控制；Mamba；相位感知建模

## Abstract

Table tennis stroke recognition from monocular 2D skeletons is challenging because discriminative cues are short, subtle, and concentrated around the hitting phase. In this work, we build a quality-controlled hit-window skeleton benchmark and study phase-aware temporal modeling for fine-grained table tennis action recognition. Starting from hit-centered 800 ms windows resampled to 48 skeleton steps, we manually remove unusable actions and problematic videos, and reconstruct samples with incorrect player tracking through manually selected target-player hit points. The final QC dataset contains 2,607 samples from 96 videos over seven stroke classes. Based on the same QC sample set, we derive a central 600 ms/T40 window and a T64 temporal-resolution control, and evaluate all models with fixed validation videos and video-level stratified group splits. Experiments show that lightweight TCN remains a strong baseline, reaching 0.6512 Macro-F1 on the QC 800 ms/T48 setting. TT-PAMamba-v1 achieves the best result in the 600 ms/T40 main table with 0.6038 Macro-F1, outperforming TCN under the same window. However, the full TT-PAMamba-v2 design is not consistently better; ablations indicate that the phase prior is beneficial, while aggressive kinematic and graph injections are sensitive to 2D pose noise. These findings suggest that robust phase-centered temporal modeling and rigorous QC protocols are essential for skeleton-based table tennis action recognition.

## 1. 引言

乒乓球击球动作通常发生在极短时间内，不同技术动作之间的差异往往集中在击球前后的腕部速度、肘肩夹角、躯干转动和随挥轨迹。例如，正手攻球、正手上旋、反手拨球、反手挑打在静态姿态上可能十分接近，但在击球相位附近的速度方向、发力链条和随挥幅度上存在细微差异。因此，乒乓球动作识别既是骨架动作识别问题，也是一个细粒度、短时序、强相位依赖的运动分析问题。

与通用骨架动作数据集不同，实际乒乓球视频通常存在混合帧率、遮挡、多人干扰、选错击球者、跳人和错误动作标注等问题。若仅依赖自动生成的 pose window，模型可能学习到错误人物或噪声轨迹；若采用样本级随机划分，同一视频中的相似场景还可能同时出现在训练集和验证集，造成虚高指标。因此，本文首先关注数据协议：以人工标注击球帧为中心构建 hit-window，经过人工质检和重建后形成 QC skeleton dataset，并采用 video-level split 保证评估可信。

在模型方面，我们研究 TT-PAMamba，即 Table Tennis Phase-Aware Mamba Network。模型尝试把 2D 坐标扩展为运动学特征，引入持拍臂相关图结构，并通过相位先验关注击球附近的关键片段。实验结果显示，TT-PAMamba-v1 在 600ms/T40 窗口上具有竞争力，但更复杂的 v2 full design 并没有稳定提升。这一结果提示：在小规模、噪声较强的 2D pose 数据上，模块设计必须足够克制，不能简单堆叠运动学、图增强和多分支融合。

本文贡献如下：

1. 构建并公开一套面向乒乓球击球识别的 QC hit-window skeleton 数据协议，保留人工修复样本并删除不可用动作和问题视频。
2. 系统比较 600ms/T40、800ms/T48 和 T64 temporal-resolution control，分析窗口长度与时间采样密度对模型表现的影响。
3. 在固定验证视频和 3-fold video-level split 下评估 TCN、ST-GCN、MST-GCN、TSkel-Mamba 和 TT-PAMamba。
4. 分析 TT-PAMamba-v2 消融，发现 phase prior 有效，而 noisy kinematic 和 dominant graph 注入仍需改进。
5. 给出面向下一版模型的清晰结论：保留 phase-centered temporal modeling，弱化或重新正则化运动学/图增强模块。

## 2. 数据集与评估协议

### 2.1 QC 基础数据集

基础数据来自 `hit800ms_t48_dataset.json`，其窗口定义为击球帧前 400ms 与后 400ms，并统一重采样到 `T=48`。随后进行人工质检：

- 删除标记为“其他”的动作。
- 删除标记为“骨架错位”的动作。
- 删除整组视频 `074, 076, 101, 102, 103`。
- 对“跳到别人”“非击球者”以及整组视频 `088, 100, 104` 做人工 hit-frame 目标人点选，并重跑候选人选择以重建 48 帧骨架窗口。
- 复查后删除整组视频 `088, 104`，保留 `100` 的人工重建结果。

最终基础数据集为：

```text
ppq_hit_window_lab/artifacts/hit800ms_t48_qc_final_drop088104_dataset.json
```

| 项目 | 数值 |
|---|---:|
| 样本数 | 2607 |
| 视频数 | 96 |
| 类别数 | 7 |
| 人工修复样本 | 91 |

人工修复样本分布为 `001=4`、`004=23`、`100=64`。最终数据集中 `074, 076, 088, 101, 102, 103, 104` 的样本数均为 0。

类别分布如下：

| 类别 | 样本数 |
|---|---:|
| backhand-block | 413 |
| backhand-flick | 377 |
| backhand-topspin | 375 |
| forehand-drive | 420 |
| forehand-flick | 424 |
| forehand-lob | 214 |
| forehand-topspin | 384 |

### 2.2 派生窗口

本文基于同一 QC 样本集合构建三个训练数据视图：

| 数据集 | 样本数 | 视频数 | 序列长度 | 说明 |
|---|---:|---:|---:|---|
| QC 600ms/T40 | 2607 | 96 | 40 | 从 QC 800ms/T48 中央裁剪 600ms 并重采样 |
| QC 800ms/T48 | 2607 | 96 | 48 | 直接复用最终 QC 基础数据集 |
| QC T64 control | 2607 | 96 | 64 | 同一 QC 800ms 时间范围重采样到 T=64 |

需要强调的是，T64 control 不是重新扩展到真实 1000ms 上下文；它只用于分析时间采样密度变化。

### 2.3 评估协议

所有固定验证实验使用同一批验证视频：

```text
006, 015, 019, 020, 024, 028, 029, 030, 037, 038, 043,
044, 059, 068, 070, 071, 084, 087, 100, 107, 109
```

训练集包含 2123 个样本，验证集包含 484 个样本，且 `group_overlap=0`。稳定性实验采用 `stratified_group_kfold, n_splits=3`。主要指标为 Accuracy 和 Macro-F1，其中 Macro-F1 作为主指标。

## 3. 方法

TT-PAMamba 的输入为 `X in R^{B x T x V x C}`，其中 `V=18`，`C=3`，对应 OpenPose body 的 `(x, y, confidence)`。整体流程包括：

1. body-centric pose normalization；
2. kinematic feature lifting；
3. dominant-arm-aware graph modeling；
4. phase-aware temporal interaction；
5. joint-level and part-level Mamba-style temporal modeling；
6. frequency-aware velocity branch；
7. feature fusion and classification。

### 3.1 运动学特征

模型从 2D pose 内部构造速度、加速度、骨向量、骨长和 wrist speed 等特征，用于补偿 2D 坐标缺失深度信息的问题。v2 中尝试加入三点平滑和小权重 residual gate，以降低差分特征对 pose jitter 的敏感性。

### 3.2 持拍臂感知图

模型根据左右手腕累计速度估计 dominant arm，并在人体自然骨架之外强化 wrist-elbow-shoulder-torso 动力链。v2 将 graph block 改为 residual gate，避免图增强直接覆盖基础 pose 表示。

### 3.3 相位先验

击球动作的判别信息集中在 hit phase 附近。v2 在 phase attention logits 中加入 center prior，使注意力默认偏向 hit-window 中心区域。消融结果显示，这是当前最有效的 v2 改动。

### 3.4 Mamba-style 时序建模

当前实现采用轻量 Mamba-style temporal block，以 depth-wise temporal convolution 和 gate 近似高效时序混合。模型分别在 joint-level 和 part-level 上沿真实时间轴建模，避免直接展平 `T x V` 后破坏骨架语义。

## 4. 实验结果

### 4.1 600ms/T40 主结果

| 模型 | Accuracy | Macro-F1 |
|---|---:|---:|
| TCN | 0.6033 | 0.5856 |
| ST-GCN | 0.5702 | 0.4888 |
| MST-GCN | 0.4979 | 0.4820 |
| TSkel-Mamba | 0.5785 | 0.5734 |
| TT-PAMamba-v1 | 0.6178 | 0.6038 |
| TT-PAMamba-v2 full | 0.6054 | 0.5530 |

在 600ms/T40 设置下，TT-PAMamba-v1 达到最高 Macro-F1，说明较短窗口配合相位/持拍臂建模具有一定优势。然而 v2 full 未能超过 v1，说明复杂模块组合仍不稳定。

### 4.2 窗口与时间分辨率对照

| 设置 | 模型 | Accuracy | Macro-F1 |
|---|---|---:|---:|
| 600ms/T40 | TCN | 0.6033 | 0.5856 |
| 600ms/T40 | TT-PAMamba-v1 | 0.6178 | 0.6038 |
| 800ms/T48 | TCN | 0.6756 | 0.6512 |
| 800ms/T48 | TT-PAMamba-v1 | 0.6116 | 0.5650 |
| T64 control | TCN | 0.6343 | 0.6442 |
| T64 control | TT-PAMamba-v1 | 0.6281 | 0.6277 |

当前单 split 下最强结果是 `800ms/T48 + TCN`，Macro-F1 为 `0.6512`。因此不能宣称 600ms 是全局最强窗口。更准确的结论是：600ms/T40 对 TT-PAMamba-v1 有利，但 TCN 在 800ms/T48 和 T64 control 上仍更强。

### 4.3 KFold 稳定性

| 模型 | Fold 0 | Fold 1 | Fold 2 | Mean Macro-F1 |
|---|---:|---:|---:|---:|
| MST-GCN | 0.5536 | 0.6775 | 0.5741 | 0.6017 |
| TT-PAMamba-v2 | 0.5456 | 0.6850 | 0.6162 | 0.6156 |
| TCN | 0.6385 | 0.7464 | 0.5870 | 0.6573 |

TCN 的 kfold 平均 Macro-F1 最高。TT-PAMamba-v2 略高于 MST-GCN，但与 TCN 仍有差距。

### 4.4 v2 消融

| 变体 | Macro-F1 |
|---|---:|
| baseline | 0.5484 |
| smooth kinematic residual | 0.5071 |
| graph residual gate | 0.4702 |
| phase prior | 0.5828 |
| part scan | 0.5239 |
| full v2 | 0.5530 |

消融显示 phase prior 是最有效的模块，但 full v2 没能保留该收益。运动学和图增强模块可能放大 2D pose jitter，part scan 和 fusion 也可能引入过拟合。因此，下一版模型应保留 phase-centered design，同时重新设计或弱化 kinematic/graph 分支。

### 4.5 类别级观察

600ms/T40 下，TCN 对 `backhand-block`、`backhand-flick` 和 `forehand-drive` 表现很好，但 `forehand-lob` 的 F1 为 0。TT-PAMamba-v2 在 `forehand-topspin` 上较强，但 `forehand-drive` 和 `forehand-lob` 仍弱。T64 control 对 `forehand-lob` 明显改善，说明该类可能需要更高时间分辨率或更长上下文来捕捉抛高和随挥信息。

## 5. 讨论

### 5.1 为什么 TCN 很强

QC 数据集规模较小，且输入是经过 hit-centered 对齐的短时序骨架。此时轻量 TCN 的 inductive bias 很合适：参数量低、优化稳定、对短程时序变化敏感。复杂图结构和多分支 Mamba-style 模块如果缺少足够数据，容易过拟合或放大 pose 噪声。

### 5.2 600ms 的意义

600ms/T40 不是当前全局最强设置，但它提供了一个更聚焦击球瞬间的窗口。在该窗口中，TT-PAMamba-v1 超过 TCN，说明相位感知建模在较短窗口中更容易发挥作用。未来可继续围绕 600ms 做更稳健的 phase-only 或 phase-lightweight 模型。

### 5.3 v2 的失败价值

v2 full 没有成功，但消融给出了清晰方向：phase prior 是有效的，其他强注入模块需要谨慎。论文中应诚实报告这一点，将其作为小样本 2D pose 场景下的模型设计经验。

## 6. 结论

本文构建了一个经过人工 QC 的 2D 乒乓球骨架动作识别数据集，并在视频级固定验证和 kfold 协议下比较多种时序模型。实验表明，QC 后的评估更可靠，轻量 TCN 是强 baseline；TT-PAMamba-v1 在 600ms/T40 主表中表现最好，但更复杂的 TT-PAMamba-v2 full design 仍不稳定。消融显示 phase-centered temporal modeling 是最有前景的方向。未来工作将重点改进 phase-lightweight TT-PAMamba、类别不均衡处理和 forehand-lob 等难类的上下文建模。

## 7. 下一步工作

1. 补跑 `TT-PAMamba-v1` 在 600ms/T40 上的 3-fold，验证固定 split 最强结果是否稳定。
2. 补跑 `phase prior only` 的 3-fold，确认 v2 消融中最强变体是否可靠。
3. 补齐 800/T64 的 ST-GCN 与 TSkel-Mamba，对照表更完整。
4. 针对 `forehand-lob` 使用 class-balanced sampler、focal loss 或 loss reweighting。
5. 将模型主线改成 `TT-PAMamba-light`：保留 phase prior，移除或弱化 kinematic/graph/part scan 的强注入。
