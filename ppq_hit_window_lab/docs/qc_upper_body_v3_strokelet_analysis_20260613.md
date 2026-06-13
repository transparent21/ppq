# TT-PAMamba-v3 Strokelet Result Analysis (2026-06-13)

## Setup

- Suite: `qc_upper_body_v3_strokelet_suite_20260613`
- Run: `qc600_upper_tt_pamamba_v3_strokelet_fixed`
- Dataset: `ppq_hit_window_lab/artifacts/qc_window_datasets/qc_hit600ms_t40_dataset.json`
- Split: `fixed_videos`, validation plan `qc_fixed_val_video_ids_seed42.json`
- Input: `upper_hips`, `seq_len=40`, `num_joints=14`
- Model: `tt_pamamba_v3` (`TTPAMambaV3StrokeletClassifier`)

## Overall Result

| model | best_epoch | Accuracy | Macro-F1 |
| --- | ---: | ---: | ---: |
| TT-PAMamba-v3 Strokelet | 4 | 0.6860 | 0.6771 |
| Upper-body TCN baseline | - | 0.6880 | 0.6807 |

TT-PAMamba-v3 Strokelet does not exceed the current upper-body TCN baseline. It is close, trailing by 0.0020 Accuracy and 0.0036 Macro-F1. The best checkpoint arrives early at epoch 4; the final epoch 60 validation score falls to Accuracy 0.6198 and Macro-F1 0.5976.

## Per-Class Observations

Topspin remains the main confusion pocket. Backhand-topspin reaches F1 0.5677 with recall 0.5867; 29 of 75 true backhand-topspin validation samples are predicted as forehand-topspin. Forehand-topspin has higher recall at 0.7532 but lower precision at 0.5225, absorbing errors from both backhand-topspin and forehand-lob.

Forehand-lob is still weak: F1 0.5143 with recall 0.4186. The dominant error is forehand-lob predicted as forehand-topspin: 19 of 43 samples. This suggests the strokelet representation captures fast upper-arm/wrist motion strongly enough to favor topspin-like motion, but does not yet separate lob trajectory shape reliably.

## Artifacts

- Summary JSON: `ppq_hit_window_lab/artifacts/qc_upper_body_v3_strokelet_reports/experiment_summary.json`
- Per-class CSV: `ppq_hit_window_lab/artifacts/qc_upper_body_v3_strokelet_reports/per_class_recall.csv`
- Paper table draft: `ppq_hit_window_lab/artifacts/qc_upper_body_v3_strokelet_reports/paper_tables.md`
- Run directory: `runs/qc_upper_body_v3_strokelet_suite_20260613/qc600_upper_tt_pamamba_v3_strokelet_fixed`
