# TT-PAMamba-v3-Strokelet-NoAttn 模型结构图说明

本文档用于论文中的模型结构配图、图注和方法部分说明。内容严格对应当前代码：

```text
D:\work\ppq\src\action_models.py::TTPAMambaV3StrokeletClassifier
```

## 1. 总体结构

TT-PAMamba-v3-Strokelet-NoAttn 是一个面向六类乒乓球击球识别的上半身骨架时序分类模型。输入为 `600ms/T40` 上半身骨架序列：

```text
X in R^{B x T x V x C}
T = 40, V = 14, C = 3
```

其中 `C=3` 表示 `(x, y, confidence)`。模型输出为：

```text
Y in R^{B x 6}
```

当前默认配置：

| Item | Value |
|---|---:|
| tokenizer | `strokelet` |
| input joints | `upper_hips`, 14 joints |
| strokelet token dim | 24 |
| hidden dim | 160 |
| temporal scan layers | 3 |
| kernel size | 5 |
| dropout | 0.2 |
| use temporal scan | True |
| use part branch | True |
| use motion attention | False |
| part gate init | 0.08 |
| scan gate init | 0.12 |
| num classes | 6 |

## 2. 论文配图 Mermaid 版本

```mermaid
flowchart LR
    X["Input Skeleton Sequence<br/>X: B x 40 x 14 x 3<br/>(x, y, confidence)"]

    D["Dominant Arm Estimation<br/>compare left/right wrist motion<br/>select racket-side arm"]

    subgraph S["Strokelet Kinematic Tokenization"]
        S1["Dominant wrist-elbow-shoulder chain"]
        S2["Relative trajectory<br/>wrist-shoulder, elbow-shoulder, shoulder-torso<br/>6 dims"]
        S3["Velocity cues<br/>wrist velocity, elbow velocity,<br/>wrist speed delta<br/>5 dims"]
        S4["Geometry cues<br/>arm-angle delta, local curvature<br/>2 dims"]
        S5["Micro-motion descriptors<br/>3-frame / 5-frame wrist-elbow displacement<br/>8 dims"]
        S6["Confidence cues<br/>wrist, elbow, shoulder confidence<br/>3 dims"]
        ST["Strokelet token<br/>z_t in R^24"]
        S1 --> S2 --> ST
        S1 --> S3 --> ST
        S1 --> S4 --> ST
        S1 --> S5 --> ST
        S1 --> S6 --> ST
    end

    E["Strokelet Encoder<br/>LayerNorm + Linear + GELU + Dropout + Linear<br/>24 -> 160"]
    P["Learnable Positional Embedding<br/>B x 40 x 160"]

    subgraph M["Main Temporal Branch"]
        M0["Token sequence<br/>H: B x 40 x 160"]
        M1["Weak Bi-Mamba Scan Block 1<br/>forward/backward scan + residual gate"]
        M2["Weak Bi-Mamba Scan Block 2"]
        M3["Weak Bi-Mamba Scan Block 3"]
        MN["LayerNorm"]
        GP["Gated Mean Pooling<br/>frame-wise sigmoid gate<br/>B x 160"]
        M0 --> M1 --> M2 --> M3 --> MN --> GP
    end

    subgraph PB["Part-level Auxiliary Branch"]
        P0["Part tokens from skeleton<br/>5 parts x 6 dims"]
        P1["Parts:<br/>dominant arm, right arm, left arm,<br/>torso, shoulders"]
        P2["Part projection<br/>6 -> 160"]
        P3["Shared Mamba Temporal Block<br/>reshape: (B x 5) x 40 x 160"]
        P4["Mean over parts<br/>B x 40 x 160"]
        P5["Gated Mean Pooling + LayerNorm<br/>B x 160"]
        P6["Weak residual fusion<br/>main + 0.08 * part"]
        P0 --> P1 --> P2 --> P3 --> P4 --> P5 --> P6
    end

    C["Classification Head<br/>Linear 160->160 + GELU + Dropout<br/>Linear 160->6"]
    Y["Class logits<br/>B x 6"]

    X --> D
    D --> S
    S --> E
    E --> P
    P --> M0
    X --> PB
    D --> PB
    GP --> P6
    P6 --> C --> Y
```

## 3. 更适合论文排版的分层示意图

```text
Input: upper-body skeleton sequence
B x 40 x 14 x 3
        |
        | 1. dominant arm estimation from wrist motion
        v
+-----------------------------------------------------------+
| Strokelet Kinematic Tokenization                          |
|                                                           |
| dominant wrist-elbow-shoulder chain                       |
|   - relative trajectory: 6 dims                           |
|   - velocity cues: 5 dims                                 |
|   - geometry cues: 2 dims                                 |
|   - micro-motion descriptors: 8 dims                      |
|   - confidence cues: 3 dims                               |
|                                                           |
| output: B x 40 x 24                                      |
+-----------------------------------------------------------+
        |
        v
+-----------------------------------------------------------+
| Strokelet Encoder                                         |
| LayerNorm -> Linear -> GELU -> Dropout -> Linear          |
| 24 dims -> 160 dims                                       |
| + learnable positional embedding                          |
| output: B x 40 x 160                                     |
+-----------------------------------------------------------+
        |
        v
+-----------------------------------------------------------+
| Main Temporal Branch                                      |
| 3 x Weak Bidirectional Mamba-style Scan                   |
| each block: forward scan + backward scan + weak gate      |
| H' = H + gamma * (BiScan(LN(H)) - LN(H))                  |
| output: B x 40 x 160                                     |
+-----------------------------------------------------------+
        |
        |-----------------------------+
        |                             |
        v                             v
+---------------------------+   +--------------------------------+
| Gated Mean Pooling        |   | Part-level Auxiliary Branch     |
| frame_gate = sigmoid(.)   |   | 5 part tokens:                  |
| output: B x 160           |   | dominant/right/left arm,        |
+---------------------------+   | torso, shoulders                |
                                | each token: pos, vel, speed, c |
                                | 6 dims -> 160 dims             |
                                | shared Mamba temporal block     |
                                | gated pooling -> B x 160        |
                                +--------------------------------+
        |                             |
        +-------------+---------------+
                      |
                      v
           pooled = main_pool + part_gate * part_pool
           part_gate init = 0.08
                      |
                      v
+-----------------------------------------------------------+
| Classification Head                                       |
| Linear 160->160 -> GELU -> Dropout -> Linear 160->6       |
+-----------------------------------------------------------+
                      |
                      v
               logits: B x 6
```

## 4. Strokelet Token 的具体组成

默认 `tokenizer="strokelet"`，每一帧构造一个 24 维 strokelet token。

| Feature group | Dim | Code-level source | Meaning |
|---|---:|---|---|
| relative trajectory | 6 | `wrist - shoulder`, `elbow - shoulder`, `shoulder - torso` | 描述主导手臂相对于肩部和躯干的局部轨迹 |
| velocity cues | 5 | `wrist_vel`, `elbow_vel`, `delta(wrist_speed)` | 描述手腕、肘部速度和速度变化 |
| geometry cues | 2 | `delta(arm_angle)`, `curvature` | 描述肘角变化和手腕局部曲率 |
| micro-motion descriptors | 8 | 3-frame / 5-frame wrist and elbow displacement | 描述短跨度微运动 |
| confidence cues | 3 | wrist, elbow, shoulder confidence | 保留姿态估计可靠性信息 |
| total | 24 | concat | 每帧 strokelet token |

其中基础轨迹特征为：

```text
r_w = wrist - shoulder
r_e = elbow - shoulder
r_s = shoulder - torso
```

速度特征为：

```text
v_w(t) = wrist(t) - wrist(t-1)
v_e(t) = elbow(t) - elbow(t-1)
delta_s_w(t) = ||v_w(t)||_2 - ||v_w(t-1)||_2
```

几何特征包括：

```text
delta_theta(t) = theta(t) - theta(t-1)
curvature(t) = cross(wrist(t)-wrist(t-1), wrist(t+1)-wrist(t)) /
               (||wrist(t)-wrist(t-1)|| * ||wrist(t+1)-wrist(t)||)
```

微运动描述子包括：

```text
wrist(t+1) - wrist(t-1)
elbow(t+1) - elbow(t-1)
wrist(t+2) - wrist(t-2)
elbow(t+2) - elbow(t-2)
```

## 5. 主干时序分支

Strokelet token 先经过 `StrokeletEncoder`：

```text
LayerNorm(24)
-> Linear(24, 160)
-> GELU
-> Dropout(0.2)
-> Linear(160, 160)
```

随后加上 learnable positional embedding，得到：

```text
H in R^{B x 40 x 160}
```

主干包含 3 层 `WeakBidirectionalMambaScan`。每层可以概括为：

```text
H_norm = LN(H)
H_fwd = MambaTemporalBlock(H_norm)
H_bwd = reverse(MambaTemporalBlock(reverse(H_norm)))
H_bi = 0.5 * (H_fwd + H_bwd)
H_out = H + gamma * (H_bi - H_norm)
```

其中 `gamma` 初始化为 `0.12`。这意味着 temporal scan 一开始以较弱残差形式参与训练，避免在小样本 noisy 2D pose 场景中过早覆盖 strokelet 表示。

## 6. Part-level Auxiliary Branch

Part 分支不是主创新点，而是结构补充。它从原始骨架中构造 5 个 part token：

| Part token | Original joints |
|---|---|
| dominant arm | selected from right/left arm |
| right arm | right shoulder, right elbow, right wrist |
| left arm | left shoulder, left elbow, left wrist |
| torso | neck, shoulders, hips |
| shoulders | right shoulder, left shoulder |

每个 part token 为 6 维：

```text
part_token = concat(mean_pos_2d, mean_velocity_2d, speed, confidence)
           in R^6
```

Part branch 流程：

```text
B x 40 x 5 x 6
-> part projection: 6 -> 160
-> reshape to (B*5) x 40 x 160
-> shared MambaTemporalBlock
-> reshape back to B x 40 x 5 x 160
-> mean over 5 parts
-> gated mean pooling
-> LayerNorm
-> part_pool in R^{B x 160}
```

最后以弱残差方式和主分支融合：

```text
pooled = main_pool + part_gate * part_pool
```

其中 `part_gate` 初始化为 `0.08`。

## 7. 为什么叫 NoAttn

代码中仍保留 motion attention pooling 分支：

```text
attn_pool = softmax(motion_attn(token)) weighted sum
pooled = main_pool + attention_gate * (attn_pool - main_pool)
```

但当前正式模型默认：

```text
use_motion_attention = False
```

因此最终使用的是 gated mean pooling，而不是额外关键帧 attention。历史消融显示，加入 motion attention pooling 后验证 Macro-F1 从 `0.7653` 降至 `0.7225`，因此正式模型命名为：

```text
TT-PAMamba-v3-Strokelet-NoAttn
```

## 8. 论文图注建议

**图 X. TT-PAMamba-v3-Strokelet-NoAttn 总体结构。**  
模型以 `600ms/T40` 上半身二维骨架序列为输入，首先根据左右手腕运动估计主导手臂，并围绕 wrist-elbow-shoulder 运动链构造 24 维 strokelet kinematic token。Strokelet token 经轻量 MLP encoder 映射到 160 维隐藏空间后，输入三层弱残差双向 Mamba-style temporal scan，以建模击球窗口内的短时运动演化。与此同时，模型从 dominant arm、right arm、left arm、torso 和 shoulders 构造 part-level auxiliary tokens，经共享 Mamba temporal block 得到部件级时序特征。最终，主分支和部件分支通过弱残差融合，并使用 gated mean pooling 与 MLP 分类头输出六类击球 logits。正式模型不启用额外 motion attention pooling。

## 9. 可以放进方法部分的简短描述

TT-PAMamba-v3-Strokelet-NoAttn first converts an upper-body skeleton sequence into task-specific strokelet tokens. Each strokelet explicitly encodes the short-range wrist-elbow-shoulder trajectory, velocity, speed variation, arm-angle variation, local curvature, short-span micro-motion descriptors, and pose confidence. The resulting 24-dimensional token is projected to a 160-dimensional hidden representation and processed by three weak-residual bidirectional Mamba-style temporal scan blocks. A lightweight part-level auxiliary branch further summarizes dominant-arm, bilateral-arm, torso, and shoulder motion tokens. The final representation is obtained by gated mean pooling and weak part residual fusion, followed by a two-layer MLP classifier. Unlike the previous full variant, the official model disables motion attention pooling, since validation results show that the additional attention branch degrades Macro-F1 under the current noisy 2D pose setting.
