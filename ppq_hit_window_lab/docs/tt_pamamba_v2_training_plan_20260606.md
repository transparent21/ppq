# TT-PAMamba-v2 改进规划与训练命令

日期：2026-06-06
目标：让论文主线围绕 **600ms/T40 是当前 TT-PAMamba 最合适的 hit-window 策略** 展开，并通过稳健门控版 TT-PAMamba-v2 提升模型效果。

## 1. 论文叙事主线

当前结果中，`fair fixed-val` 是最适合支撑数据窗口结论的证据，因为它固定了同一批验证视频，避免自动 split 造成的验证集难度偏差。

| 设置 | Macro-F1 |
|---|---:|
| fair 600ms/T40 + TT-PAMamba-v1 | 0.6003 |
| fair 800ms/T48 + TT-PAMamba-v1 | 0.5526 |
| fair 1000ms/T64 + TT-PAMamba-v1 | 0.5020 |

因此论文中建议这样写：

> For TT-PAMamba, the 600ms/T40 hit-centered window provides the best trade-off between discriminative temporal context and contamination from neighboring strokes. Longer windows such as 1000ms/T64 may introduce follow-through and adjacent-hit noise, while 800ms/T48 is less stable under the fixed-validation protocol.

需要注意：`fair 800ms/T48 + TCN = 0.6187` 仍然高于 TT-PAMamba-v1。因此模型主张要通过 TT-PAMamba-v2 来争取，而不是直接用 v1 强行宣称领先。

## 2. TT-PAMamba-v1 的问题

消融显示：

| 版本 | Macro-F1 |
|---|---:|
| baseline | 0.5524 |
| + kinematic | 0.4879 |
| + dominant graph | 0.4802 |
| + phase MTI | 0.5079 |
| + part-level scan | 0.5366 |
| full TT-PAMamba-v1 | 0.5526 |

这说明 v1 的领域模块没有稳定带来增益。主要问题是：

1. 速度/加速度直接由 noisy 2D pose 差分得到，容易放大抖动。
2. kinematic feature 直接替代输入投影，注入太强。
3. dominant graph 直接改变拓扑，若 dominant arm 判断错会强化错误路径。
4. phase attention 完全由速度峰值学习，容易被噪声峰值拉偏。

## 3. TT-PAMamba-v2 已实现的改动

代码位置：`src/action_models.py::TTPAMambaClassifier`

新增 v2 参数：

```json
{
  "kinematic_smooth": "tri3",
  "kinematic_residual": true,
  "kinematic_gate_init": 0.1,
  "graph_residual_gate": true,
  "graph_gate_init": 0.1,
  "phase_center_prior": 2.0,
  "fusion": "gated"
}
```

### 3.1 Kinematic smoothing

在计算 velocity / acceleration 前，对坐标做三点平滑：

```text
p'_t = 0.25 p_{t-1} + 0.5 p_t + 0.25 p_{t+1}
```

目的：降低 OpenPose 抖动对速度、加速度和频域分支的影响。

### 3.2 Kinematic residual gate

v1：

```text
x = KinematicFeatureLifting(raw_pose)
```

v2：

```text
x = BasePoseProjection(raw_pose) + gamma_kin * KinematicFeatureLifting(smoothed_pose)
gamma_kin init = 0.1
```

目的：让模型保留原始姿态主干，只把运动学信息作为小权重补充。

### 3.3 Dominant graph residual gate

v1：

```text
x = DominantGraphBlock(x)
```

v2：

```text
graph_out = DominantGraphBlock(x)
x = x + gamma_graph * (graph_out - x)
gamma_graph init = 0.1
```

目的：dominant arm graph 不再强行改变表示，而是作为可学习的小幅修正。

### 3.4 Phase center prior

hit-window 已经以击球帧为中心，因此 phase attention 应默认偏向窗口中心。v2 在 phase logits 中加入中心先验：

```text
logit_t = logit_t - lambda * (t_norm - 0.5)^2
lambda = 2.0
```

目的：防止相位注意力被偶发速度噪声拉到窗口边缘。

## 4. 最小训练矩阵

优先跑以下 6 个实验：

| Run | 数据 | Split | 目的 |
|---|---|---|---|
| `ttv2_hit600_t40_fixed_val` | hit600ms_t40 | fixed-val | 主结果，验证 600ms/T40 + v2 |
| `ttv2_hit800_t48_fixed_val` | hit800ms_t48 | fixed-val | 与 v1 800ms/T48 对比 |
| `ttv2_hit600_t40_stratified_group` | hit600ms_t40 | stratified_group | 与历史自动 split 表衔接 |
| `ttv2_hit600_t40_kfold0` | hit600ms_t40 | 3-fold fold0 | 稳定性 |
| `ttv2_hit600_t40_kfold1` | hit600ms_t40 | 3-fold fold1 | 稳定性 |
| `ttv2_hit600_t40_kfold2` | hit600ms_t40 | 3-fold fold2 | 稳定性 |

这些实验已经加入：

```text
scripts/train/run_hit_window_experiment_suite.py --suite ttv2
```

## 5. 推荐训练命令

### 5.1 跑完整 TT-PAMamba-v2 矩阵

```powershell
D:\opt\module\software\anaconda\envs\openmmlab\python.exe scripts/train/run_hit_window_experiment_suite.py --suite ttv2 --suite_name hit_window_suite_20260606_ttv2 --resume_existing --epochs 60 --batch_size 32 --amp
```

### 5.2 只快速 smoke 一个实验

```powershell
D:\opt\module\software\anaconda\envs\openmmlab\python.exe scripts/train/run_hit_window_experiment_suite.py --suite ttv2 --suite_name hit_window_suite_ttv2_smoke --limit_experiments 1 --epochs 1 --batch_size 8 --num_workers 0 --amp
```

### 5.3 跑完后汇总

```powershell
D:\opt\module\software\anaconda\envs\openmmlab\python.exe scripts/train/summarize_hit_window_experiments.py --runs_root runs --pattern "hit_window_suite_*" --include_existing runs/mstgcn_hit800ms_t48_stratified_group --output_dir ppq_hit_window_lab/artifacts/experiment_reports
```

### 5.4 查看 TT-PAMamba-v2 表格

```powershell
Select-String -Path ppq_hit_window_lab/artifacts/experiment_reports/paper_tables.md -Pattern "TT-PAMamba-v2" -Context 0,20
```

## 6. 论文中如何判断 v2 是否成功

### 最低成功线

| 对照 | Macro-F1 |
|---|---:|
| fair 600ms/T40 + TT-PAMamba-v1 | 0.6003 |

如果 `ttv2_hit600_t40_fixed_val` 超过 `0.6003`，说明 v2 改动有效。

### 强成功线

| 对照 | Macro-F1 |
|---|---:|
| fair 800ms/T48 + TCN | 0.6187 |

如果 `ttv2_hit600_t40_fixed_val` 超过 `0.6187`，就可以把 TT-PAMamba-v2 作为主方法写得更有底气。

### 稳定性成功线

比较 600ms/T40 的 3-fold：

```text
ttv2_hit600_t40_kfold0/1/2
```

如果 mean Macro-F1 高于当前 `hit800 clean TT-PAMamba-v1 kfold mean = 0.6788`，则可以支撑：

> 600ms/T40 with TT-PAMamba-v2 improves both fixed-validation performance and cross-video stability.

## 7. 后续可选消融

如果 v2 有提升，再补以下消融：

| 消融 | 参数 |
|---|---|
| no smoothing | `"kinematic_smooth": "none"` |
| no kin residual | `"kinematic_residual": false` |
| larger kin gate | `"kinematic_gate_init": 0.2` |
| no graph gate | `"graph_residual_gate": false` |
| weak phase prior | `"phase_center_prior": 1.0` |
| strong phase prior | `"phase_center_prior": 4.0` |

如果 v2 没提升，不建议继续做这些细消融，应优先回到数据质量和类别混淆分析。
