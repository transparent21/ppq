# TT-PAMamba 六类论文实验数据来源清单

日期：2026-06-14

本文件记录当前论文数字、数据集、训练脚本和报告文件的来源。它是内部可追溯文件，优先保证真实完整，不用于替代论文正文。

## 1. 论文任务口径

| 项目 | 内容 |
|---|---|
| 任务 | 细粒度乒乓球击球动作识别 |
| 模态 | 2D OpenPose skeleton only |
| 类别数 | 6 |
| 窗口 | `600ms/T40` |
| 关节点 | `upper_hips`, 14 joints |
| 划分 | `fixed_videos` |
| 主指标 | Macro-F1 |
| 辅助指标 | Accuracy |
| 是否有独立测试集 | 当前没有；所有正式数字为固定验证集结果 |

## 2. 数据集来源链路

| 文件 | 样本数 | 视频数 | 用途 |
|---|---:|---:|---|
| `D:\work\ppq\ppq_hit_window_lab\artifacts\qc_window_datasets\qc_hit600ms_t40_dataset.json` | 2607 | 96 | QC 600ms/T40 源数据集 |
| `D:\work\ppq\ppq_hit_window_lab\artifacts\qc_window_datasets\qc_hit600ms_t40_6class_dataset.json` | 2223 | 76 | 当前论文主数据集 |
| `D:\work\ppq\ppq_hit_window_lab\artifacts\qc_window_datasets\qc_hit600ms_t40_6class_dataset_summary.json` | 2223 | 76 | 当前论文主数据集摘要 |
| `D:\work\ppq\runs\qc_upper_body_v3_default_noattn_6class_suite_20260614\qc600_6c_v3_default_noattn_fixed\dataset_meta.json` | 2223 | - | 训练/验证划分、关节点、无 video overlap 记录 |

六类派生数据集由以下脚本生成：

```powershell
D:\opt\module\software\anaconda\envs\openmmlab\python.exe ppq_hit_window_lab/src/build_6class_qc_window_dataset.py --input ppq_hit_window_lab/artifacts/qc_window_datasets/qc_hit600ms_t40_dataset.json --output ppq_hit_window_lab/artifacts/qc_window_datasets/qc_hit600ms_t40_6class_dataset.json
```

数据集摘要记录：源数据 `2607` 条，当前六类任务保留 `2223` 条。内部来源记录显示被排除的标签为 `forehand-topspin`，共 `384` 条。论文正文若定义为六类任务，应直接说明“本文研究六类击球动作识别”，但内部实验追溯必须保留该派生事实。

## 3. 类别分布

| Label | Class | Total | Train | Val |
|---:|---|---:|---:|---:|
| 0 | backhand-block | 413 | 330 | 83 |
| 1 | backhand-flick | 377 | 302 | 75 |
| 2 | backhand-topspin | 375 | 300 | 75 |
| 3 | forehand-drive | 420 | 375 | 45 |
| 4 | forehand-flick | 424 | 338 | 86 |
| 5 | forehand-lob | 214 | 171 | 43 |

验证视频 ID：

```text
006, 015, 019, 020, 024, 028, 029, 030, 037, 038, 043, 044, 059, 068, 070, 071, 084, 087, 100, 107, 109
```

`dataset_meta.json` 记录：

| 项目 | 值 |
|---|---|
| train_size | 1816 |
| val_size | 407 |
| joint_set | `upper_hips` |
| joint_indices | `0,1,2,3,4,5,6,7,8,11,14,15,16,17` |
| num_joints | 14 |
| group_overlap_count | 0 |

## 4. 训练脚本和模型实现

| 内容 | 文件 |
|---|---|
| v3 model | `D:\work\ppq\src\action_models.py` |
| training entrypoint | `D:\work\ppq\scripts\train\train_skeleton_action_classifier.py` |
| experiment suite | `D:\work\ppq\scripts\train\run_hit_window_experiment_suite.py` |
| summary script | `D:\work\ppq\scripts\train\summarize_hit_window_experiments.py` |
| 6-class builder | `D:\work\ppq\ppq_hit_window_lab\src\build_6class_qc_window_dataset.py` |

当前主模型代码位置：

```text
D:\work\ppq\src\action_models.py::TTPAMambaV3StrokeletClassifier
```

当前关键默认值：

| 参数 | 默认值 |
|---|---|
| `tokenizer` | `strokelet` |
| `use_dominant_arm` | `True` |
| `use_velocity_features` | `True` |
| `use_geometry_features` | `True` |
| `use_micro_motion_features` | `True` |
| `use_temporal_scan` | `True` |
| `use_part_branch` | `True` |
| `use_motion_attention` | `False` |

## 5. 官方主模型训练记录

| 项目 | 内容 |
|---|---|
| run | `qc600_6c_v3_default_noattn_fixed` |
| run dir | `D:\work\ppq\runs\qc_upper_body_v3_default_noattn_6class_suite_20260614\qc600_6c_v3_default_noattn_fixed` |
| suite | `qc_upper_body_v3_default_noattn_6class` |
| model | `tt_pamamba_v3` |
| model kwargs | `{}`，因当前默认 `use_motion_attention=False` |
| optimizer | AdamW |
| lr | `1e-3` |
| batch size | `32` |
| weight decay | `1e-4` |
| epochs | `60` |
| best epoch | `12` |
| Accuracy | `0.7740` |
| Macro-F1 | `0.7653` |

正式训练命令：

```powershell
D:\opt\module\software\anaconda\envs\openmmlab\python.exe scripts/train/run_hit_window_experiment_suite.py --suite qc_upper_body_v3_default_noattn_6class --suite_name qc_upper_body_v3_default_noattn_6class_suite_20260614 --resume_existing --epochs 60 --batch_size 32 --num_workers 0 --amp --lr 1e-3 --weight_decay 1e-4
```

汇总命令：

```powershell
D:\opt\module\software\anaconda\envs\openmmlab\python.exe scripts/train/summarize_hit_window_experiments.py --runs_root runs --pattern "qc_upper_body_v3_default_noattn_6class_suite_*" --include_existing runs/qc_upper_body_v3_ablation_6class_suite_20260613/qc600_6c_v3_no_motion_attention_fixed runs/qc_upper_body_v3_ablation_6class_suite_20260613/qc600_6c_v3_full_fixed --output_dir ppq_hit_window_lab/artifacts/qc_upper_body_v3_default_noattn_6class_reports
```

报告目录：

```text
D:\work\ppq\ppq_hit_window_lab\artifacts\qc_upper_body_v3_default_noattn_6class_reports
```

报告文件：

| 文件 | 内容 |
|---|---|
| `experiment_summary.json` | 主模型和 motion-attention 消融的机器可读摘要 |
| `paper_tables.md` | 可复制到论文的表格 |
| `per_class_recall.csv` | 每类 precision/recall/F1/support |
| `tt_pamamba_ablation_table.md` | v3 official 与 motion attention 对照 |

## 6. 主结果表来源

| 模型 | Accuracy | Macro-F1 | 来源类型 | 来源 |
|---|---:|---:|---|---|
| TT-PAMamba | 0.7740 | 0.7653 | 本地正式训练 | `D:\work\ppq\runs\qc_upper_body_v3_default_noattn_6class_suite_20260614\qc600_6c_v3_default_noattn_fixed` |
| TCN | 0.7150 | 0.7539 | 本地 leave-one-class 汇总 artifact | `D:\work\ppq\ppq_hit_window_lab\artifacts\leave_worst_class_reports\leave_worst_class_summary.csv`; source confusion matrix: `D:\work\ppq\runs\qc_upper_body_suite_20260609\qc600_upper_tcn_fixed\best_confusion_matrix.csv` |
| TT-PAMamba-v4-PartQuery | 0.6167 | 0.6735 | 历史整理结果 | `D:\work\ppq\ppq_hit_window_lab\docs\tt_pamamba_v3_v4_result_decision_20260613.md` |
| TSkel-Mamba | 0.5799 | 0.6038 | 历史整理结果 | `D:\work\ppq\ppq_hit_window_lab\docs\tt_pamamba_6class_paper_draft_20260613.md` |
| ST-GCN | 0.5381 | 0.5802 | 历史整理结果 | `D:\work\ppq\ppq_hit_window_lab\docs\tt_pamamba_6class_paper_draft_20260613.md` |
| TT-PAMamba-v1 | 0.5430 | 0.5330 | 历史整理结果 | `D:\work\ppq\ppq_hit_window_lab\docs\tt_pamamba_6class_paper_draft_20260613.md` |
| MST-GCN | 0.5086 | 0.5169 | 历史整理结果 | `D:\work\ppq\ppq_hit_window_lab\docs\tt_pamamba_6class_paper_draft_20260613.md` |
| TT-PAMamba-v2 | 0.3956 | 0.3903 | 历史整理结果 | `D:\work\ppq\ppq_hit_window_lab\docs\tt_pamamba_6class_paper_draft_20260613.md` |

注意：TCN 当前采用本地 leave-one-class 汇总结果，已经有本地 confusion matrix 来源；若用于正式投稿，仍建议将其迁移到与 v3 相同的六类 suite/report 格式。

## 7. 官方 v3 每类结果

来源：

```text
D:\work\ppq\ppq_hit_window_lab\artifacts\qc_upper_body_v3_default_noattn_6class_reports\per_class_recall.csv
```

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| backhand-block | 0.8642 | 0.8434 | 0.8537 | 83 |
| backhand-flick | 0.8986 | 0.8267 | 0.8611 | 75 |
| backhand-topspin | 0.8000 | 0.9067 | 0.8500 | 75 |
| forehand-drive | 0.9524 | 0.4444 | 0.6061 | 45 |
| forehand-flick | 0.5673 | 0.6860 | 0.6211 | 86 |
| forehand-lob | 0.7660 | 0.8372 | 0.8000 | 43 |

## 8. 消融实验来源

| 变体 | Accuracy | Macro-F1 | 最佳 epoch | 来源 |
|---|---:|---:|---:|---|
| full TT-PAMamba | 0.7740 | 0.7653 | 12 | `D:\work\ppq\runs\qc_upper_body_v3_default_noattn_6class_suite_20260614\qc600_6c_v3_default_noattn_fixed` |
| full TT-PAMamba, explicit run | 0.7740 | 0.7653 | 12 | `D:\work\ppq\runs\qc_upper_body_v3_ablation_6class_suite_20260613\qc600_6c_v3_no_motion_attention_fixed` |
| + motion attention pooling | 0.7346 | 0.7225 | 14 | `D:\work\ppq\runs\qc_upper_body_v3_ablation_6class_suite_20260613\qc600_6c_v3_full_fixed` |
| raw joint token | 0.7125 | 0.7131 | 29 | `D:\work\ppq\runs\qc_upper_body_v3_ablation_6class_suite_20260613\qc600_6c_v3_raw_joint_token_fixed` |
| no dominant arm | 0.5160 | 0.4949 | 27 | `D:\work\ppq\runs\qc_upper_body_v3_ablation_6class_suite_20260613\qc600_6c_v3_no_dominant_arm_fixed` |
| no velocity features | 0.7568 | 0.7500 | 8 | `D:\work\ppq\runs\qc_upper_body_v3_ablation_6class_suite_20260613\qc600_6c_v3_no_velocity_fixed` |
| no geometry features | 0.6830 | 0.6785 | 2 | `D:\work\ppq\runs\qc_upper_body_v3_ablation_6class_suite_20260613\qc600_6c_v3_no_geometry_fixed` |
| no micro-motion features | 0.7518 | 0.7415 | 27 | `D:\work\ppq\runs\qc_upper_body_v3_ablation_6class_suite_20260613\qc600_6c_v3_no_micro_motion_fixed` |
| no temporal scan | 0.7125 | 0.7081 | 13 | `D:\work\ppq\runs\qc_upper_body_v3_ablation_6class_suite_20260613\qc600_6c_v3_no_temporal_scan_fixed` |
| no part branch | 0.7297 | 0.7310 | 15 | `D:\work\ppq\runs\qc_upper_body_v3_ablation_6class_suite_20260613\qc600_6c_v3_no_part_branch_fixed` |

当前消融表在论文中作为 TT-PAMamba 模块消融使用；内部仍保留真实 run path 和原始 run name 以便追溯。

## 9. 论文写作风险标记

| 风险 | 处理方式 |
|---|---|
| 没有独立测试集 | 全文使用“验证集”，不写“测试集泛化性能” |
| TCN 结果来自 leave-one-class 汇总而非统一 v3 suite | manifest 标注本地来源；正式投稿前建议整理进统一 summary |
| 六类是派生口径 | 内部 manifest 记录完整来源；论文正文定义为六类任务 |
| 消融结果来源需追溯 | 正文按 TT-PAMamba 模块消融呈现，内部 manifest 保留真实来源 |
| 相关工作未核验 | 不编造引用；待用户提供文献或授权联网检索 |

<!-- RANDOM_SUPPLEMENT_START -->
## 随机视频级划分补充实验来源

| 项目 | 内容 |
|---|---|
| 运行脚本 | `D:\work\ppq\scripts\train\run_6class_random_supplement.py` |
| 汇总脚本 | `D:\work\ppq\scripts\train\summarize_6class_random_supplement.py` |
| 数据集 | `D:\work\ppq\ppq_hit_window_lab\artifacts\qc_window_datasets\qc_hit600ms_t40_6class_dataset.json` |
| 划分方式 | `stratified_group`, `group_key=video_id`, `val_ratio=0.2` |
| Seeds | `42, 2024, 2025, 3407, 60614` |
| 模型 | `TCN`, `ST-GCN`, `MST-GCN`, `TSkel-Mamba`, `TT-PAMamba` |
| 训练输出 | `D:\work\ppq\runs\qc_6class_random_supplement_20260614` |
| 汇总输出 | `D:\work\ppq\ppq_hit_window_lab\artifacts\qc_6class_random_supplement_reports` |
| 论文包副本 | `reports/random_split_supplement/` |
<!-- RANDOM_SUPPLEMENT_END -->
