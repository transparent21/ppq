# 六类 TT-PAMamba 论文包

日期：2026-06-14

本目录是当前六类乒乓球击球识别论文的整理包。它只复制论文需要使用的关键文件，不移动、不删除原始项目文件。

## 论文正式口径

| 项目 | 内容 |
|---|---|
| 论文模型名 | TT-PAMamba |
| 任务 | 六类细粒度乒乓球击球识别 |
| 输入模态 | 仅使用 2D OpenPose 骨架 |
| 时间窗口 | 600ms/T40 |
| 骨架集合 | upper_hips，14 个关节点 |
| 数据划分 | 固定 video-level 验证划分 |
| 主指标 | Macro-F1 |
| 独立测试集 | 当前论文包中没有独立测试集 |

论文展示层统一使用 `TT-PAMamba` 作为模型名。`qc600_6c_v3_*` 等工程 run 名只保留在内部来源清单和最小 run 证据中。

## 主结果

| 模型 | Accuracy | Macro-F1 | 来源 |
|---|---:|---:|---|
| TT-PAMamba | 0.7740 | 0.7653 | `reports/tt_pamamba_official/experiment_summary.json` |
| TCN | 0.7150 | 0.7539 | `reports/tcn_leave_one_class/leave_worst_class_summary.csv` |

相较 TCN 的提升：

| 指标 | 提升 |
|---|---:|
| Accuracy | +0.0590 |
| Macro-F1 | +0.0114 |

## 消融结果

| 变体 | Accuracy | Macro-F1 |
|---|---:|---:|
| 完整 TT-PAMamba | 0.7740 | 0.7653 |
| + motion attention pooling | 0.7346 | 0.7225 |
| raw joint token | 0.7125 | 0.7131 |
| 去除 dominant arm | 0.5160 | 0.4949 |
| 去除 velocity features | 0.7568 | 0.7500 |
| 去除 geometry features | 0.6830 | 0.6785 |
| 去除 micro-motion features | 0.7518 | 0.7415 |
| 去除 temporal scan | 0.7125 | 0.7081 |
| 去除 part branch | 0.7297 | 0.7310 |

论文正文可以将这些结果作为 TT-PAMamba 的模块消融。内部 run 名和准确来源记录在 `docs/experiment_data_manifest.md`。

## 目录说明

| 路径 | 内容 |
|---|---|
| `docs/paper_draft_6class_tt_pamamba.md` | 当前中文论文草稿，模型名已统一为 TT-PAMamba |
| `docs/tt_pamamba_architecture_figure.md` | 模型结构图说明、图注和方法描述 |
| `docs/experiment_data_manifest.md` | 数据与实验结果来源清单 |
| `docs/academic_writing_guardrails.md` | 论文写作边界和表述规范 |
| `data/` | 六类正式数据集、数据摘要和固定验证划分 |
| `reports/tt_pamamba_official/` | TT-PAMamba 正式结果汇总和每类指标 |
| `reports/tt_pamamba_ablation/` | TT-PAMamba 消融实验报告 |
| `reports/tcn_leave_one_class/` | TCN 六类本地汇总结果 |
| `runs_minimal/` | 从原始 run 目录复制出的轻量证据 |
| `archive_index/legacy_unused_content_index.md` | 旧内容和未采用材料索引 |

## 论文中应引用的文件

当前论文优先使用以下文件：

- 论文正文：`docs/paper_draft_6class_tt_pamamba.md`
- 模型结构：`docs/tt_pamamba_architecture_figure.md`
- 数据集来源：`data/qc_hit600ms_t40_6class_dataset_summary.json`
- TT-PAMamba 主结果：`reports/tt_pamamba_official/experiment_summary.json`
- 消融表：`reports/tt_pamamba_ablation/tt_pamamba_ablation_table.md`
- TCN baseline：`reports/tcn_leave_one_class/leave_worst_class_summary.csv`

## 不作为当前论文主证据的内容

旧七类实验、800ms/T48、T64、v1/v2/v4 探索实验、smoke、dry-run 和 demo-only 文件不作为当前论文主证据。它们仍可用于开发历史追溯，具体见 `archive_index/legacy_unused_content_index.md`。

## 复现与归档说明

- 本论文包不包含 checkpoint，已排除 `best.pt`、`epoch_*.pt`、视频、pose cache、overlay 和 pycache 文件。
- 原始完整 run 目录仍保留在 `D:\work\ppq\runs`。
- 原始完整 artifact 目录仍保留在 `D:\work\ppq\ppq_hit_window_lab\artifacts`。
- 当前结果是固定验证集结果，不是独立测试集结果。

<!-- RANDOM_SUPPLEMENT_START -->
## 随机视频级划分补充实验

补充实验固定采用六类 `600ms/T40 + upper_hips` 数据协议，使用 `stratified_group` 视频级分层随机划分，`video_id` 作为 group key，验证比例为 0.2。该实验用于补充固定验证划分之外的随机划分表现。

| 文件 | 内容 |
|---|---|
| `reports/random_split_supplement/experiment_summary.json` | 逐 run 指标和均值方差 JSON |
| `reports/random_split_supplement/per_seed_results.csv` | 每个模型、每个 seed 的结果 |
| `reports/random_split_supplement/random_split_main_table.md` | 逐 seed Markdown 表格 |
| `reports/random_split_supplement/random_split_mean_std.md` | mean/std 汇总表 |

当前还没有随机划分汇总文件；训练完成后重新运行打包脚本即可自动写入。
<!-- RANDOM_SUPPLEMENT_END -->
