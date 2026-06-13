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

## Upper-Body QC Window Comparisons

| run | joint_set | dataset | seq_len | model | best_epoch | accuracy | macro_f1 |
| --- | --- | --- | --- | --- | --- | --- | --- |

## Upper-Body QC 600ms KFold

| run | joint_set | model | fold | best_epoch | accuracy | macro_f1 |
| --- | --- | --- | --- | --- | --- | --- |

## Upper-Body QC 600ms TT-PAMamba-v2 Ablation

| run | joint_set | kinematic | dominant_graph | phase_mti | part_mamba | frequency | fusion | macro_f1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |

## Upper-Body QC 600ms TT-PAMamba-v4 PartQuery

| run | joint_set | dataset | seq_len | model | best_epoch | accuracy | macro_f1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| qc600_upper_tt_pamamba_v4_partquery_fixed | upper_hips | ppq_hit_window_lab/artifacts/qc_window_datasets/qc_hit600ms_t40_dataset.json | 40 | tt_pamamba_v4 | 7 | 0.6446 | 0.6555 |
