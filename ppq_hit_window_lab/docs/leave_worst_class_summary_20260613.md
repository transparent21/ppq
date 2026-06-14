# Leave-Worst-Class Evaluation Summary

Date: 2026-06-13

## Protocol

- For every run, compute the original 7-class metrics from `best_confusion_matrix.csv`.
- Identify the worst class as the class with the lowest original F1 for that run.
- Remove only the ground-truth samples of that worst class and recompute a strict 6-class subset metric.
- Predictions into the removed class from retained classes are still counted as errors.
- This is a post-hoc diagnostic table, not a replacement for the official 7-class benchmark.

## Key Demo Takeaways

- TT-PAMamba-v4 official 7-class Macro-F1 is `0.6555`; removing its worst class `backhand-topspin` gives `0.7048` Macro-F1 on `409` retained samples.
- The v4 leave-worst-class gain is `0.0494` Macro-F1, useful as a diagnostic/demo result but not a main benchmark claim.
- In the upper-body 600ms main group, the best leave-worst-class subset Macro-F1 is `0.7539` from `qc600_upper_tcn_fixed`.

## Upper-Body QC 600ms Main Results

| run | model | body | window | fold | orig_f1 | orig_acc | removed_class | removed_f1 | removed_support | subset_n | subset_f1 | subset_acc | delta_f1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| qc600_upper_tcn_fixed | tcn | upper_hips | 600ms/T40 |  | 0.6807 | 0.6880 | forehand-topspin | 0.4970 | 77 | 407 | 0.7539 | 0.7150 | 0.0731 |
| qc600_upper_tt_pamamba_v4_partquery_fixed | tt_pamamba_v4 | upper_hips | 600ms/T40 |  | 0.6555 | 0.6446 | backhand-topspin | 0.5067 | 75 | 409 | 0.7048 | 0.6699 | 0.0494 |
| qc600_upper_tskel_mamba_fixed | tskel_mamba | upper_hips | 600ms/T40 |  | 0.5891 | 0.6054 | forehand-lob | 0.2683 | 43 | 441 | 0.6607 | 0.6395 | 0.0716 |
| qc600_upper_stgcn_fixed | stgcn | upper_hips | 600ms/T40 |  | 0.5408 | 0.5517 | forehand-lob | 0.0000 | 43 | 441 | 0.6454 | 0.6054 | 0.1046 |
| qc600_upper_tt_pamamba_v1_fixed | tt_pamamba_v1 | upper_hips | 600ms/T40 |  | 0.5248 | 0.5744 | forehand-lob | 0.0000 | 43 | 441 | 0.6360 | 0.6304 | 0.1112 |
| qc600_upper_mstgcn_fixed | mstgcn | upper_hips | 600ms/T40 |  | 0.4726 | 0.4773 | forehand-flick | 0.3378 | 86 | 398 | 0.5294 | 0.4849 | 0.0568 |
| qc600_upper_tt_pamamba_v2_fixed | tt_pamamba_v2 | upper_hips | 600ms/T40 |  | 0.3746 | 0.4194 | forehand-drive | 0.0000 | 45 | 439 | 0.4585 | 0.4624 | 0.0839 |

## Upper-Body QC Window Comparisons

| run | model | body | window | fold | orig_f1 | orig_acc | removed_class | removed_f1 | removed_support | subset_n | subset_f1 | subset_acc | delta_f1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| qc1000_upper_tcn_fixed | tcn | upper_hips | T64 control |  | 0.6108 | 0.6343 | forehand-lob | 0.0000 | 43 | 441 | 0.7351 | 0.6961 | 0.1242 |
| qc800_upper_tt_pamamba_v1_fixed | tt_pamamba_v1 | upper_hips | 800ms/T48 |  | 0.5905 | 0.6612 | forehand-lob | 0.0000 | 43 | 441 | 0.7121 | 0.7256 | 0.1216 |
| qc800_upper_tcn_fixed | tcn | upper_hips | 800ms/T48 |  | 0.5997 | 0.6198 | forehand-lob | 0.2532 | 43 | 441 | 0.6766 | 0.6576 | 0.0769 |
| qc800_upper_mstgcn_fixed | mstgcn | upper_hips | 800ms/T48 |  | 0.6054 | 0.5971 | forehand-lob | 0.4286 | 43 | 441 | 0.6469 | 0.6213 | 0.0415 |
| qc1000_upper_tt_pamamba_v1_fixed | tt_pamamba_v1 | upper_hips | T64 control |  | 0.5084 | 0.5372 | forehand-lob | 0.0000 | 43 | 441 | 0.6141 | 0.5896 | 0.1058 |
| qc1000_upper_mstgcn_fixed | mstgcn | upper_hips | T64 control |  | 0.5398 | 0.5455 | forehand-lob | 0.2609 | 43 | 441 | 0.6033 | 0.5782 | 0.0635 |
| qc1000_upper_tt_pamamba_v2_fixed | tt_pamamba_v2 | upper_hips | T64 control |  | 0.4699 | 0.5310 | forehand-drive | 0.0000 | 45 | 439 | 0.5697 | 0.5854 | 0.0999 |
| qc800_upper_tt_pamamba_v2_fixed | tt_pamamba_v2 | upper_hips | 800ms/T48 |  | 0.4051 | 0.4628 | forehand-drive | 0.0000 | 45 | 439 | 0.4930 | 0.5103 | 0.0879 |

## Upper-Body QC 600ms KFold

| run | model | body | window | fold | orig_f1 | orig_acc | removed_class | removed_f1 | removed_support | subset_n | subset_f1 | subset_acc | delta_f1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| qc600_upper_tcn_kfold1 | tcn | upper_hips | 600ms/T40 | 1 | 0.7991 | 0.8290 | forehand-lob | 0.5175 | 72 | 852 | 0.8640 | 0.8556 | 0.0649 |
| qc600_upper_mstgcn_kfold1 | mstgcn | upper_hips | 600ms/T40 | 1 | 0.7341 | 0.7716 | forehand-lob | 0.4493 | 72 | 852 | 0.7999 | 0.8005 | 0.0658 |
| qc600_upper_tt_pamamba_v1_kfold1 | tt_pamamba_v1 | upper_hips | 600ms/T40 | 1 | 0.7105 | 0.7587 | forehand-lob | 0.4071 | 72 | 852 | 0.7844 | 0.7958 | 0.0739 |
| qc600_upper_mstgcn_kfold0 | mstgcn | upper_hips | 600ms/T40 | 0 | 0.6470 | 0.6927 | forehand-lob | 0.0421 | 72 | 709 | 0.7783 | 0.7602 | 0.1313 |
| qc600_upper_tt_pamamba_v1_kfold0 | tt_pamamba_v1 | upper_hips | 600ms/T40 | 0 | 0.6348 | 0.7055 | forehand-lob | 0.0482 | 72 | 709 | 0.7694 | 0.7743 | 0.1346 |
| qc600_upper_tt_pamamba_v1_kfold2 | tt_pamamba_v1 | upper_hips | 600ms/T40 | 2 | 0.6132 | 0.6741 | forehand-lob | 0.0762 | 70 | 832 | 0.7296 | 0.7260 | 0.1164 |
| qc600_upper_tcn_kfold2 | tcn | upper_hips | 600ms/T40 | 2 | 0.6420 | 0.6885 | forehand-lob | 0.2835 | 70 | 832 | 0.7233 | 0.7248 | 0.0813 |
| qc600_upper_tt_pamamba_v2_kfold0 | tt_pamamba_v2 | upper_hips | 600ms/T40 | 0 | 0.5669 | 0.6402 | forehand-lob | 0.0000 | 72 | 709 | 0.7076 | 0.7052 | 0.1407 |
| qc600_upper_tcn_kfold0 | tcn | upper_hips | 600ms/T40 | 0 | 0.6093 | 0.6440 | forehand-lob | 0.2791 | 72 | 709 | 0.6851 | 0.6841 | 0.0758 |
| qc600_upper_tt_pamamba_v2_kfold2 | tt_pamamba_v2 | upper_hips | 600ms/T40 | 2 | 0.5816 | 0.6419 | forehand-lob | 0.1702 | 70 | 832 | 0.6738 | 0.6863 | 0.0922 |
| qc600_upper_mstgcn_kfold2 | mstgcn | upper_hips | 600ms/T40 | 2 | 0.5754 | 0.6430 | forehand-lob | 0.1505 | 70 | 832 | 0.6695 | 0.6887 | 0.0941 |
| qc600_upper_tt_pamamba_v2_kfold1 | tt_pamamba_v2 | upper_hips | 600ms/T40 | 1 | 0.5915 | 0.6104 | forehand-lob | 0.3415 | 72 | 852 | 0.6502 | 0.6291 | 0.0587 |

## Upper-Body QC 600ms TT-PAMamba-v2 Ablation

| run | model | body | window | fold | orig_f1 | orig_acc | removed_class | removed_f1 | removed_support | subset_n | subset_f1 | subset_acc | delta_f1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| qc600_upper_v2_ablate_part_scan_fixed | tt_pamamba_v2 | upper_hips | 600ms/T40 |  | 0.5819 | 0.6240 | forehand-lob | 0.2647 | 43 | 441 | 0.6535 | 0.6644 | 0.0716 |
| qc600_upper_v2_ablate_baseline_fixed | tt_pamamba_v2 | upper_hips | 600ms/T40 |  | 0.5464 | 0.5620 | forehand-lob | 0.0345 | 43 | 441 | 0.6504 | 0.6145 | 0.1040 |
| qc600_upper_v2_ablate_kin_residual_fixed | tt_pamamba_v2 | upper_hips | 600ms/T40 |  | 0.5386 | 0.5599 | forehand-lob | 0.0964 | 43 | 441 | 0.6361 | 0.6054 | 0.0976 |
| qc600_upper_v2_ablate_graph_gate_fixed | tt_pamamba_v2 | upper_hips | 600ms/T40 |  | 0.5283 | 0.5599 | forehand-lob | 0.0755 | 43 | 441 | 0.6221 | 0.6100 | 0.0938 |
| qc600_upper_v2_ablate_phase_prior_fixed | tt_pamamba_v2 | upper_hips | 600ms/T40 |  | 0.4298 | 0.4669 | forehand-lob | 0.1500 | 43 | 441 | 0.4921 | 0.4989 | 0.0623 |
| qc600_upper_v2_ablate_full_fixed | tt_pamamba_v2 | upper_hips | 600ms/T40 |  | 0.3746 | 0.4194 | forehand-drive | 0.0000 | 45 | 439 | 0.4585 | 0.4624 | 0.0839 |

## Full-Body QC 600-Focus Main Results

| run | model | body | window | fold | orig_f1 | orig_acc | removed_class | removed_f1 | removed_support | subset_n | subset_f1 | subset_acc | delta_f1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| qc600_tcn_fixed | tcn | full_body | 600ms/T40 |  | 0.5856 | 0.6033 | forehand-lob | 0.0000 | 43 | 441 | 0.7065 | 0.6621 | 0.1209 |
| qc600_tt_pamamba_v1_fixed | tt_pamamba_v1 | full_body | 600ms/T40 |  | 0.6038 | 0.6178 | backhand-topspin | 0.2574 | 75 | 409 | 0.7058 | 0.6993 | 0.1021 |
| qc600_tskel_mamba_fixed | tskel_mamba | full_body | 600ms/T40 |  | 0.5734 | 0.5785 | forehand-lob | 0.2469 | 43 | 441 | 0.6439 | 0.6122 | 0.0705 |
| qc600_tt_pamamba_v2_fixed | tt_pamamba_v2 | full_body | 600ms/T40 |  | 0.5530 | 0.6054 | forehand-lob | 0.1493 | 43 | 441 | 0.6397 | 0.6531 | 0.0868 |
| qc600_mstgcn_fixed | mstgcn | full_body | 600ms/T40 |  | 0.4820 | 0.4979 | forehand-flick | 0.1301 | 86 | 398 | 0.6066 | 0.5854 | 0.1246 |
| qc600_stgcn_fixed | stgcn | full_body | 600ms/T40 |  | 0.4888 | 0.5702 | forehand-lob | 0.0000 | 43 | 441 | 0.5891 | 0.6259 | 0.1004 |

## Full-Body QC Window Comparisons

| run | model | body | window | fold | orig_f1 | orig_acc | removed_class | removed_f1 | removed_support | subset_n | subset_f1 | subset_acc | delta_f1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| qc800_tcn_fixed | tcn | full_body | 800ms/T48 |  | 0.6512 | 0.6756 | forehand-lob | 0.2326 | 43 | 441 | 0.7413 | 0.7188 | 0.0901 |
| qc1000_tcn_fixed | tcn | full_body | T64 control |  | 0.6442 | 0.6343 | backhand-topspin | 0.4513 | 75 | 409 | 0.6966 | 0.6430 | 0.0524 |
| qc800_tt_pamamba_v1_fixed | tt_pamamba_v1 | full_body | 800ms/T48 |  | 0.5650 | 0.6116 | forehand-lob | 0.0000 | 43 | 441 | 0.6831 | 0.6712 | 0.1181 |
| qc1000_tt_pamamba_v1_fixed | tt_pamamba_v1 | full_body | T64 control |  | 0.6277 | 0.6281 | forehand-lob | 0.4235 | 43 | 441 | 0.6769 | 0.6485 | 0.0492 |
| qc800_tt_pamamba_v2_fixed | tt_pamamba_v2 | full_body | 800ms/T48 |  | 0.5496 | 0.6302 | forehand-drive | 0.0000 | 45 | 439 | 0.6697 | 0.6948 | 0.1202 |
| qc1000_mstgcn_fixed | mstgcn | full_body | T64 control |  | 0.5290 | 0.5826 | forehand-lob | 0.0702 | 43 | 441 | 0.6259 | 0.6349 | 0.0969 |
| qc1000_tt_pamamba_v2_fixed | tt_pamamba_v2 | full_body | T64 control |  | 0.5174 | 0.5682 | forehand-lob | 0.0364 | 43 | 441 | 0.6167 | 0.6213 | 0.0993 |
| qc800_mstgcn_fixed | mstgcn | full_body | 800ms/T48 |  | 0.4648 | 0.5248 | forehand-lob | 0.0299 | 43 | 441 | 0.5574 | 0.5737 | 0.0926 |

## Full-Body QC 600ms KFold

| run | model | body | window | fold | orig_f1 | orig_acc | removed_class | removed_f1 | removed_support | subset_n | subset_f1 | subset_acc | delta_f1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| qc600_tcn_kfold1 | tcn | full_body | 600ms/T40 | 1 | 0.7464 | 0.7825 | forehand-lob | 0.4615 | 72 | 852 | 0.8144 | 0.8134 | 0.0680 |
| qc600_tt_pamamba_v2_kfold1 | tt_pamamba_v2 | full_body | 600ms/T40 | 1 | 0.6850 | 0.7294 | forehand-lob | 0.3247 | 72 | 852 | 0.7674 | 0.7617 | 0.0824 |
| qc600_mstgcn_kfold1 | mstgcn | full_body | 600ms/T40 | 1 | 0.6775 | 0.7121 | backhand-topspin | 0.4253 | 123 | 801 | 0.7552 | 0.7628 | 0.0777 |
| qc600_tcn_kfold0 | tcn | full_body | 600ms/T40 | 0 | 0.6385 | 0.6492 | forehand-lob | 0.3077 | 72 | 709 | 0.7124 | 0.6756 | 0.0738 |
| qc600_tt_pamamba_v2_kfold2 | tt_pamamba_v2 | full_body | 600ms/T40 | 2 | 0.6162 | 0.6530 | forehand-lob | 0.3853 | 70 | 832 | 0.6718 | 0.6827 | 0.0556 |
| qc600_tcn_kfold2 | tcn | full_body | 600ms/T40 | 2 | 0.5870 | 0.6319 | forehand-lob | 0.2617 | 70 | 832 | 0.6633 | 0.6683 | 0.0762 |
| qc600_mstgcn_kfold0 | mstgcn | full_body | 600ms/T40 | 0 | 0.5536 | 0.6261 | forehand-lob | 0.0727 | 72 | 709 | 0.6579 | 0.6841 | 0.1044 |
| qc600_mstgcn_kfold2 | mstgcn | full_body | 600ms/T40 | 2 | 0.5741 | 0.6164 | forehand-lob | 0.2073 | 70 | 832 | 0.6522 | 0.6478 | 0.0781 |
| qc600_tt_pamamba_v2_kfold0 | tt_pamamba_v2 | full_body | 600ms/T40 | 0 | 0.5456 | 0.6428 | forehand-drive | 0.0984 | 45 | 736 | 0.6333 | 0.6780 | 0.0877 |

## Full-Body QC 600ms TT-PAMamba-v2 Ablation

| run | model | body | window | fold | orig_f1 | orig_acc | removed_class | removed_f1 | removed_support | subset_n | subset_f1 | subset_acc | delta_f1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| qc600_v2_ablate_phase_prior_fixed | tt_pamamba_v2 | full_body | 600ms/T40 |  | 0.5828 | 0.6322 | forehand-lob | 0.0714 | 43 | 441 | 0.6924 | 0.6893 | 0.1096 |
| qc600_v2_ablate_full_fixed | tt_pamamba_v2 | full_body | 600ms/T40 |  | 0.5530 | 0.6054 | forehand-lob | 0.1493 | 43 | 441 | 0.6397 | 0.6531 | 0.0868 |
| qc600_v2_ablate_part_scan_fixed | tt_pamamba_v2 | full_body | 600ms/T40 |  | 0.5239 | 0.5661 | forehand-lob | 0.0000 | 43 | 441 | 0.6313 | 0.6213 | 0.1074 |
| qc600_v2_ablate_baseline_fixed | tt_pamamba_v2 | full_body | 600ms/T40 |  | 0.5484 | 0.5537 | forehand-lob | 0.2526 | 43 | 441 | 0.6156 | 0.5805 | 0.0672 |
| qc600_v2_ablate_kin_residual_fixed | tt_pamamba_v2 | full_body | 600ms/T40 |  | 0.5071 | 0.5434 | forehand-lob | 0.0000 | 43 | 441 | 0.6117 | 0.5964 | 0.1045 |
| qc600_v2_ablate_graph_gate_fixed | tt_pamamba_v2 | full_body | 600ms/T40 |  | 0.4702 | 0.5207 | forehand-drive | 0.0000 | 45 | 439 | 0.5601 | 0.5740 | 0.0899 |

## KFold Mean Summary

| section | model | body | window | folds | orig_f1_mean | subset_f1_mean | delta_f1_mean | orig_acc_mean | subset_acc_mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Full-Body QC 600ms KFold | mstgcn | full_body | 600ms/T40 | 3 | 0.6017 | 0.6884 | 0.0867 | 0.6515 | 0.6982 |
| Full-Body QC 600ms KFold | tcn | full_body | 600ms/T40 | 3 | 0.6573 | 0.7300 | 0.0727 | 0.6879 | 0.7191 |
| Full-Body QC 600ms KFold | tt_pamamba_v2 | full_body | 600ms/T40 | 3 | 0.6156 | 0.6908 | 0.0752 | 0.6751 | 0.7075 |
| Upper-Body QC 600ms KFold | mstgcn | upper_hips | 600ms/T40 | 3 | 0.6521 | 0.7492 | 0.0971 | 0.7025 | 0.7498 |
| Upper-Body QC 600ms KFold | tcn | upper_hips | 600ms/T40 | 3 | 0.6835 | 0.7574 | 0.0740 | 0.7205 | 0.7548 |
| Upper-Body QC 600ms KFold | tt_pamamba_v1 | upper_hips | 600ms/T40 | 3 | 0.6528 | 0.7611 | 0.1083 | 0.7127 | 0.7654 |
| Upper-Body QC 600ms KFold | tt_pamamba_v2 | upper_hips | 600ms/T40 | 3 | 0.5800 | 0.6772 | 0.0972 | 0.6308 | 0.6735 |

## Files

- CSV summary: `ppq_hit_window_lab/artifacts/leave_worst_class_reports/leave_worst_class_summary.csv`
- Main Markdown summary: `ppq_hit_window_lab/docs/leave_worst_class_summary_20260613.md`

## Reporting Warning

Use these tables only as diagnostic or demo subset results. The official paper benchmark should still report the full 7-class results unless the paper explicitly defines a 6-class task and explains which class was excluded before evaluation.
