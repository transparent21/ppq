# Hit-Window Experiment Tables

## Main Results

| run | dataset | model | split | best_epoch | accuracy | macro_f1 | overlap |
| --- | --- | --- | --- | --- | --- | --- | --- |

## TT-PAMamba Ablation

| run | kinematic | dominant_graph | phase_mti | part_mamba | frequency | fusion | macro_f1 |
| --- | --- | --- | --- | --- | --- | --- | --- |

## Data Strategy

| run | dataset | seq_len | model | macro_f1 | accuracy |
| --- | --- | --- | --- | --- | --- |

## KFold

| run | model | fold | best_epoch | accuracy | macro_f1 |
| --- | --- | --- | --- | --- | --- |

## Fair Fixed-Val Comparisons

| run | dataset | seq_len | model | best_epoch | accuracy | macro_f1 |
| --- | --- | --- | --- | --- | --- | --- |

## TT-PAMamba-v2

| run | dataset | seq_len | split | fold | best_epoch | accuracy | macro_f1 |
| --- | --- | --- | --- | --- | --- | --- | --- |

## QC 600ms Main Results

| run | dataset | seq_len | model | best_epoch | accuracy | macro_f1 | overlap |
| --- | --- | --- | --- | --- | --- | --- | --- |

## QC Window Comparisons

| run | dataset | seq_len | model | best_epoch | accuracy | macro_f1 |
| --- | --- | --- | --- | --- | --- | --- |

## QC 600ms KFold

| run | model | fold | best_epoch | accuracy | macro_f1 |
| --- | --- | --- | --- | --- | --- |

## QC 600ms TT-PAMamba-v2 Ablation

| run | kinematic | dominant_graph | phase_mti | part_mamba | frequency | fusion | macro_f1 |
| --- | --- | --- | --- | --- | --- | --- | --- |

## Upper-Body QC 600ms Main Results

| run | joint_set | dataset | seq_len | model | best_epoch | accuracy | macro_f1 | overlap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| qc600_upper_mstgcn_fixed | upper_hips | ppq_hit_window_lab/artifacts/qc_window_datasets/qc_hit600ms_t40_dataset.json | 40 | mstgcn | 11 | 0.4773 | 0.4726 | 0 |
| qc600_upper_stgcn_fixed | upper_hips | ppq_hit_window_lab/artifacts/qc_window_datasets/qc_hit600ms_t40_dataset.json | 40 | stgcn | 15 | 0.5517 | 0.5408 | 0 |
| qc600_upper_tcn_fixed | upper_hips | ppq_hit_window_lab/artifacts/qc_window_datasets/qc_hit600ms_t40_dataset.json | 40 | tcn | 6 | 0.6880 | 0.6807 | 0 |
| qc600_upper_tskel_mamba_fixed | upper_hips | ppq_hit_window_lab/artifacts/qc_window_datasets/qc_hit600ms_t40_dataset.json | 40 | tskel_mamba | 8 | 0.6054 | 0.5891 | 0 |
| qc600_upper_tt_pamamba_v1_fixed | upper_hips | ppq_hit_window_lab/artifacts/qc_window_datasets/qc_hit600ms_t40_dataset.json | 40 | tt_pamamba | 26 | 0.5744 | 0.5248 | 0 |
| qc600_upper_tt_pamamba_v2_fixed | upper_hips | ppq_hit_window_lab/artifacts/qc_window_datasets/qc_hit600ms_t40_dataset.json | 40 | tt_pamamba | 36 | 0.4194 | 0.3746 | 0 |

## Upper-Body QC Window Comparisons

| run | joint_set | dataset | seq_len | model | best_epoch | accuracy | macro_f1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| qc1000_upper_mstgcn_fixed | upper_hips | ppq_hit_window_lab/artifacts/qc_window_datasets/qc_hit1000ms_t64_dataset.json | 64 | mstgcn | 25 | 0.5455 | 0.5398 |
| qc1000_upper_tcn_fixed | upper_hips | ppq_hit_window_lab/artifacts/qc_window_datasets/qc_hit1000ms_t64_dataset.json | 64 | tcn | 5 | 0.6343 | 0.6108 |
| qc1000_upper_tt_pamamba_v1_fixed | upper_hips | ppq_hit_window_lab/artifacts/qc_window_datasets/qc_hit1000ms_t64_dataset.json | 64 | tt_pamamba | 10 | 0.5372 | 0.5084 |
| qc1000_upper_tt_pamamba_v2_fixed | upper_hips | ppq_hit_window_lab/artifacts/qc_window_datasets/qc_hit1000ms_t64_dataset.json | 64 | tt_pamamba | 33 | 0.5310 | 0.4699 |
| qc800_upper_mstgcn_fixed | upper_hips | ppq_hit_window_lab/artifacts/qc_window_datasets/qc_hit800ms_t48_dataset.json | 48 | mstgcn | 17 | 0.5971 | 0.6054 |
| qc800_upper_tcn_fixed | upper_hips | ppq_hit_window_lab/artifacts/qc_window_datasets/qc_hit800ms_t48_dataset.json | 48 | tcn | 43 | 0.6198 | 0.5997 |
| qc800_upper_tt_pamamba_v1_fixed | upper_hips | ppq_hit_window_lab/artifacts/qc_window_datasets/qc_hit800ms_t48_dataset.json | 48 | tt_pamamba | 13 | 0.6612 | 0.5905 |
| qc800_upper_tt_pamamba_v2_fixed | upper_hips | ppq_hit_window_lab/artifacts/qc_window_datasets/qc_hit800ms_t48_dataset.json | 48 | tt_pamamba | 32 | 0.4628 | 0.4051 |

## Upper-Body QC 600ms KFold

| run | joint_set | model | fold | best_epoch | accuracy | macro_f1 |
| --- | --- | --- | --- | --- | --- | --- |
| qc600_upper_mstgcn_kfold0 | upper_hips | mstgcn | 0 | 23 | 0.6927 | 0.6470 |
| qc600_upper_mstgcn_kfold1 | upper_hips | mstgcn | 1 | 34 | 0.7716 | 0.7341 |
| qc600_upper_mstgcn_kfold2 | upper_hips | mstgcn | 2 | 11 | 0.6430 | 0.5754 |
| qc600_upper_tcn_kfold0 | upper_hips | tcn | 0 | 11 | 0.6440 | 0.6093 |
| qc600_upper_tcn_kfold1 | upper_hips | tcn | 1 | 8 | 0.8290 | 0.7991 |
| qc600_upper_tcn_kfold2 | upper_hips | tcn | 2 | 35 | 0.6885 | 0.6420 |
| qc600_upper_tt_pamamba_v1_kfold0 | upper_hips | tt_pamamba | 0 | 31 | 0.7055 | 0.6348 |
| qc600_upper_tt_pamamba_v1_kfold1 | upper_hips | tt_pamamba | 1 | 52 | 0.7587 | 0.7105 |
| qc600_upper_tt_pamamba_v1_kfold2 | upper_hips | tt_pamamba | 2 | 33 | 0.6741 | 0.6132 |
| qc600_upper_tt_pamamba_v2_kfold0 | upper_hips | tt_pamamba | 0 | 8 | 0.6402 | 0.5669 |
| qc600_upper_tt_pamamba_v2_kfold1 | upper_hips | tt_pamamba | 1 | 36 | 0.6104 | 0.5915 |
| qc600_upper_tt_pamamba_v2_kfold2 | upper_hips | tt_pamamba | 2 | 13 | 0.6419 | 0.5816 |

## Upper-Body QC 600ms TT-PAMamba-v2 Ablation

| run | joint_set | kinematic | dominant_graph | phase_mti | part_mamba | frequency | fusion | macro_f1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| qc600_upper_v2_ablate_baseline_fixed | upper_hips | False | False | False | False | False | concat | 0.5464 |
| qc600_upper_v2_ablate_full_fixed | upper_hips | True | True | True | True | True | gated | 0.3746 |
| qc600_upper_v2_ablate_graph_gate_fixed | upper_hips | True | True | False | False | False | concat | 0.5283 |
| qc600_upper_v2_ablate_kin_residual_fixed | upper_hips | True | False | False | False | False | concat | 0.5386 |
| qc600_upper_v2_ablate_part_scan_fixed | upper_hips | True | True | True | True | False | concat | 0.5819 |
| qc600_upper_v2_ablate_phase_prior_fixed | upper_hips | True | True | True | False | False | concat | 0.4298 |
