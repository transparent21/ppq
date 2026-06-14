# 旧内容与未采用材料索引

日期：2026-06-14

本文件记录当前六类 TT-PAMamba 论文不再作为主证据使用的材料。原始文件没有被移动或删除；本索引只标注其状态和不采用原因。

## 已被替代的论文草稿

| 路径 | 状态 | 原因 |
|---|---|---|
| `D:\work\ppq\ppq_hit_window_lab\docs\tt_pamamba_6class_paper_draft_20260614.md` | 已替代 | 早期草稿，仍含工程模型后缀 |
| `D:\work\ppq\ppq_hit_window_lab\docs\tt_pamamba_6class_paper_draft_20260613.md` | 已替代 | 最终命名和 TCN 结果更新前的六类草稿 |
| `D:\work\ppq\ppq_hit_window_lab\docs\tt_pamamba_paper_draft.md` | 历史材料 | 早期宽口径 TT-PAMamba 草稿 |
| `D:\work\ppq\ppq_hit_window_lab\docs\tt_pamamba_paper_draft_qc_20260609.md` | 历史材料 | 使用了不同任务设置的旧 QC 草稿 |

## 探索性模型报告

| 路径 | 状态 | 原因 |
|---|---|---|
| `D:\work\ppq\ppq_hit_window_lab\docs\tt_pamamba_v4_partquery_results.md` | 诊断材料 | v4 分析，不是当前主模型 |
| `D:\work\ppq\ppq_hit_window_lab\docs\tt_pamamba_v3_v4_result_decision_20260613.md` | 诊断材料 | 模型选择过程记录 |
| `D:\work\ppq\ppq_hit_window_lab\docs\demo_v4_partquery_safe_showcase_20260613.md` | 演示材料 | 临时展示材料 |
| `D:\work\ppq\ppq_hit_window_lab\docs\demo_v4_leave_one_class_out_20260613.md` | 演示材料 | 临时 leave-one-class 展示 |
| `D:\work\ppq\ppq_hit_window_lab\docs\leave_worst_class_summary_20260613.md` | 诊断材料 | 可用于追溯，但论文包 README 以打包后的 CSV 为准 |

## 旧实验报告

| 路径 | 状态 | 原因 |
|---|---|---|
| `D:\work\ppq\ppq_hit_window_lab\artifacts\qc_upper_body_reports` | 历史材料 | 上半身七类和混合实验 suite |
| `D:\work\ppq\ppq_hit_window_lab\artifacts\qc_600_focus_reports` | 历史材料 | 早期 QC 600ms 重点实验 |
| `D:\work\ppq\ppq_hit_window_lab\artifacts\legacy_experiment_archive_20260607` | 历史材料 | 前期实验归档 |
| `D:\work\ppq\ppq_hit_window_lab\artifacts\qc_upper_body_v4_partquery_reports` | 诊断材料 | v4 结果，不是当前论文主模型 |
| `D:\work\ppq\ppq_hit_window_lab\artifacts\qc_upper_body_smoke_reports` | 冒烟材料 | 只用于确认训练链路，不作为论文结果 |
| `D:\work\ppq\ppq_hit_window_lab\artifacts\qc_upper_body_v3_ablation_6class_smoke_reports` | 冒烟材料 | 只用于确认消融链路，不作为论文结果 |

## 旧 run 目录

| 路径 | 状态 | 原因 |
|---|---|---|
| `D:\work\ppq\runs\qc_upper_body_smoke` | 冒烟材料 | 非正式训练 |
| `D:\work\ppq\runs\qc_upper_body_dryrun` | dry-run 材料 | 非正式训练 |
| `D:\work\ppq\runs\qc_600_focus_smoke` | 冒烟材料 | 非正式训练 |
| `D:\work\ppq\runs\hit_window_suite_20260603_000200` | 历史材料 | 最终设置前的实验 |
| `D:\work\ppq\runs\hit_window_suite_20260603_000233` | 历史材料 | 最终设置前的实验 |
| `D:\work\ppq\runs\hit_window_suite_20260603_000615` | 历史材料 | 最终设置前的实验 |
| `D:\work\ppq\runs\hit_window_suite_20260604_continued` | 历史材料 | 旧七类/旧消融设置 |
| `D:\work\ppq\runs\hit_window_suite_20260605_fair_fixed_val` | 历史材料 | 早期 fixed-val 窗口对照 |
| `D:\work\ppq\runs\hit_window_suite_20260606_ttv2` | 历史材料 | v2 探索实验 |
| `D:\work\ppq\runs\qc_upper_body_v3_default_noattn_6class_smoke` | 冒烟材料 | 当前模型冒烟测试，不作为正式结果 |

## 当前论文包中的主证据

当前论文应使用以下材料，而不是上面的历史材料：

| 证据类型 | 论文包路径 |
|---|---|
| 论文正文 | `docs/paper_draft_6class_tt_pamamba.md` |
| 模型结构说明 | `docs/tt_pamamba_architecture_figure.md` |
| 正式数据集 | `data/qc_hit600ms_t40_6class_dataset.json` |
| TT-PAMamba 主结果 | `reports/tt_pamamba_official/experiment_summary.json` |
| TT-PAMamba 消融实验 | `reports/tt_pamamba_ablation/tt_pamamba_ablation_table.md` |
| TCN baseline | `reports/tcn_leave_one_class/leave_worst_class_summary.csv` |
