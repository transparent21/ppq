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
| qc600_mstgcn_fixed | ppq_hit_window_lab/artifacts/qc_window_datasets/qc_hit600ms_t40_dataset.json | 40 | mstgcn | 12 | 0.4979 | 0.4820 | 0 |
| qc600_stgcn_fixed | ppq_hit_window_lab/artifacts/qc_window_datasets/qc_hit600ms_t40_dataset.json | 40 | stgcn | 17 | 0.5702 | 0.4888 | 0 |
| qc600_tcn_fixed | ppq_hit_window_lab/artifacts/qc_window_datasets/qc_hit600ms_t40_dataset.json | 40 | tcn | 19 | 0.6033 | 0.5856 | 0 |
| qc600_tskel_mamba_fixed | ppq_hit_window_lab/artifacts/qc_window_datasets/qc_hit600ms_t40_dataset.json | 40 | tskel_mamba | 14 | 0.5785 | 0.5734 | 0 |
| qc600_tt_pamamba_v1_fixed | ppq_hit_window_lab/artifacts/qc_window_datasets/qc_hit600ms_t40_dataset.json | 40 | tt_pamamba | 6 | 0.6178 | 0.6038 | 0 |
| qc600_tt_pamamba_v2_fixed | ppq_hit_window_lab/artifacts/qc_window_datasets/qc_hit600ms_t40_dataset.json | 40 | tt_pamamba | 21 | 0.6054 | 0.5530 | 0 |

## QC Window Comparisons

| run | dataset | seq_len | model | best_epoch | accuracy | macro_f1 |
| --- | --- | --- | --- | --- | --- | --- |
| qc1000_mstgcn_fixed | ppq_hit_window_lab/artifacts/qc_window_datasets/qc_hit1000ms_t64_dataset.json | 64 | mstgcn | 22 | 0.5826 | 0.5290 |
| qc1000_tcn_fixed | ppq_hit_window_lab/artifacts/qc_window_datasets/qc_hit1000ms_t64_dataset.json | 64 | tcn | 10 | 0.6343 | 0.6442 |
| qc1000_tt_pamamba_v1_fixed | ppq_hit_window_lab/artifacts/qc_window_datasets/qc_hit1000ms_t64_dataset.json | 64 | tt_pamamba | 19 | 0.6281 | 0.6277 |
| qc1000_tt_pamamba_v2_fixed | ppq_hit_window_lab/artifacts/qc_window_datasets/qc_hit1000ms_t64_dataset.json | 64 | tt_pamamba | 8 | 0.5682 | 0.5174 |
| qc800_mstgcn_fixed | ppq_hit_window_lab/artifacts/qc_window_datasets/qc_hit800ms_t48_dataset.json | 48 | mstgcn | 28 | 0.5248 | 0.4648 |
| qc800_tcn_fixed | ppq_hit_window_lab/artifacts/qc_window_datasets/qc_hit800ms_t48_dataset.json | 48 | tcn | 11 | 0.6756 | 0.6512 |
| qc800_tt_pamamba_v1_fixed | ppq_hit_window_lab/artifacts/qc_window_datasets/qc_hit800ms_t48_dataset.json | 48 | tt_pamamba | 37 | 0.6116 | 0.5650 |
| qc800_tt_pamamba_v2_fixed | ppq_hit_window_lab/artifacts/qc_window_datasets/qc_hit800ms_t48_dataset.json | 48 | tt_pamamba | 12 | 0.6302 | 0.5496 |

## QC 600ms KFold

| run | model | fold | best_epoch | accuracy | macro_f1 |
| --- | --- | --- | --- | --- | --- |
| qc600_mstgcn_kfold0 | mstgcn | 0 | 6 | 0.6261 | 0.5536 |
| qc600_mstgcn_kfold1 | mstgcn | 1 | 29 | 0.7121 | 0.6775 |
| qc600_mstgcn_kfold2 | mstgcn | 2 | 4 | 0.6164 | 0.5741 |
| qc600_tcn_kfold0 | tcn | 0 | 10 | 0.6492 | 0.6385 |
| qc600_tcn_kfold1 | tcn | 1 | 5 | 0.7825 | 0.7464 |
| qc600_tcn_kfold2 | tcn | 2 | 53 | 0.6319 | 0.5870 |
| qc600_tt_pamamba_v2_kfold0 | tt_pamamba | 0 | 22 | 0.6428 | 0.5456 |
| qc600_tt_pamamba_v2_kfold1 | tt_pamamba | 1 | 32 | 0.7294 | 0.6850 |
| qc600_tt_pamamba_v2_kfold2 | tt_pamamba | 2 | 14 | 0.6530 | 0.6162 |

## QC 600ms TT-PAMamba-v2 Ablation

| run | kinematic | dominant_graph | phase_mti | part_mamba | frequency | fusion | macro_f1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| qc600_v2_ablate_baseline_fixed | False | False | False | False | False | concat | 0.5484 |
| qc600_v2_ablate_full_fixed | True | True | True | True | True | gated | 0.5530 |
| qc600_v2_ablate_graph_gate_fixed | True | True | False | False | False | concat | 0.4702 |
| qc600_v2_ablate_kin_residual_fixed | True | False | False | False | False | concat | 0.5071 |
| qc600_v2_ablate_part_scan_fixed | True | True | True | True | False | concat | 0.5239 |
| qc600_v2_ablate_phase_prior_fixed | True | True | True | False | False | concat | 0.5828 |
