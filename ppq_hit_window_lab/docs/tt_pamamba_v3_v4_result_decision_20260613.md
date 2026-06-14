# TT-PAMamba v3/v4 Result Decision Notes

Date: 2026-06-13

## Executive Decision

Current official TT-PAMamba-v4-PartQuery result uses:

- Model: `tt_pamamba_v4`
- Run: `qc600_upper_tt_pamamba_v4_partquery_fixed`
- Dataset: `ppq_hit_window_lab/artifacts/qc_window_datasets/qc_hit600ms_t40_dataset.json`
- Joint set: `upper_hips`
- Split: `fixed_videos`
- Validation plan: `ppq_hit_window_lab/artifacts/qc_window_datasets/qc_fixed_val_video_ids_seed42.json`
- Training config: `lr=1e-3`, `batch_size=32`, `weight_decay=1e-4`
- Best checkpoint: epoch 7 of 60

This configuration is the official v4 result for later paper analysis. The lower-learning-rate, higher-regularization, label-smoothing, dropout, and smaller-batch variants did not improve Macro-F1, so further blind hyperparameter sweeping is not recommended.

## Overall Comparison

| model | setting | accuracy | macro-f1 | decision |
| --- | --- | ---: | ---: | --- |
| TCN | upper-body 600ms/T40 | 0.6880 | 0.6807 | Current strongest performance baseline |
| TT-PAMamba-v4-PartQuery | upper-body 600ms/T40 | 0.6446 | 0.6555 | Not a TCN replacement yet; useful as trajectory-aware model |

v4 is stronger than the earlier full TT-PAMamba-v2 direction, but it still trails the TCN baseline by 0.0253 Macro-F1. Its value is not raw leaderboard dominance yet; its value is that it gives a cleaner method story and a strong positive signal on forehand-topspin.

## Hyperparameter Sweep Summary

| config | best epoch | accuracy | macro-f1 | decision |
| --- | ---: | ---: | ---: | --- |
| `lr=1e-3, bs=32, wd=1e-4` | 7 | 0.6446 | 0.6555 | Official v4 config |
| `lr=3e-4, wd=1e-4` | 12 | 0.5909 | 0.5649 | Too weak |
| `lr=5e-4, wd=5e-4` | 4 | 0.5806 | 0.5744 | Too weak |
| `lr=5e-4, wd=1e-3, label_smoothing=0.05` | 4 | 0.6095 | 0.5907 | Better than other variants, still weak |
| `lr=5e-4, wd=5e-4, dropout=0.35` | 10 | 0.5888 | 0.5812 | Too weak |
| `lr=1e-3, bs=16, wd=1e-4` | 8 | 0.6260 | 0.5893 | Worse than `bs=32` |

Interpretation: v4 peaks early and then overfits, but simply lowering learning rate or increasing regularization does not fix the main failure modes. The next improvement should be structural or loss-level, not another broad learning-rate sweep.

## Per-Class Findings

| class | TCN F1 | v4 F1 | delta | interpretation |
| --- | ---: | ---: | ---: | --- |
| backhand-topspin | 0.5366 | 0.5067 | -0.0299 | v4 does not solve backhand-side topspin confusion |
| forehand-topspin | 0.4970 | 0.6193 | +0.1222 | strongest positive signal for v4 |
| forehand-lob | 0.5714 | 0.5319 | -0.0395 | v4 is weaker than TCN on lob |

Full v4 per-class metrics:

| class | precision | recall | f1 | support |
| --- | ---: | ---: | ---: | ---: |
| backhand-block | 0.5941 | 0.7229 | 0.6522 | 83 |
| backhand-flick | 0.9091 | 0.4000 | 0.5556 | 75 |
| backhand-topspin | 0.5067 | 0.5067 | 0.5067 | 75 |
| forehand-drive | 0.9778 | 0.9778 | 0.9778 | 45 |
| forehand-flick | 0.9153 | 0.6279 | 0.7448 | 86 |
| forehand-lob | 0.4902 | 0.5814 | 0.5319 | 43 |
| forehand-topspin | 0.5083 | 0.7922 | 0.6193 | 77 |

## Confusion Matrix Notes

The v4 confusion matrix shows these important behaviors:

- Forehand-topspin confused as forehand-drive or forehand-flick drops from 16 cases in TCN to 5 cases in v4.
- Forehand-topspin recall rises to 0.7922, supporting the claim that explicit upper-limb trajectory tokenization helps this class.
- Backhand-topspin confused as forehand-topspin remains 29 cases, so side-specific topspin separation is still weak.
- Forehand-lob confused as forehand-topspin is essentially unchanged, 16 to 17 cases.
- Backhand-flick is the largest new failure mode: 38 of 75 validation samples are predicted as backhand-block.

The copied v4 artifacts are stored in:

- `ppq_hit_window_lab/artifacts/qc_upper_body_v4_partquery_reports/experiment_summary.json`
- `ppq_hit_window_lab/artifacts/qc_upper_body_v4_partquery_reports/paper_tables.md`
- `ppq_hit_window_lab/artifacts/qc_upper_body_v4_partquery_reports/per_class_recall.csv`
- `ppq_hit_window_lab/artifacts/qc_upper_body_v4_partquery_reports/best_confusion_matrix.csv`

## Paper Positioning

Do not present v4 as the current best-performing model. The safe paper positioning is:

> TT-PAMamba-v4-PartQuery is a trajectory-aware extension designed to test whether task-specific upper-limb trajectory tokenization and soft part-query temporal aggregation can reduce fine-grained stroke confusion. It improves forehand-topspin recognition substantially, but its current version remains below the TCN baseline in overall Macro-F1 due to backhand-side confusion.

This is a useful method-analysis result, but not enough to replace TCN as the main performance model. If v4 is kept in the paper, it should be framed as an innovation-oriented diagnostic model or a promising extension, unless later structural changes close the remaining gap.

## Next Step

Further work should target the two concrete failure modes instead of changing generic training parameters:

- Add a side-aware or handedness-aware constraint to reduce `backhand-topspin -> forehand-topspin`.
- Add a class-boundary auxiliary loss or pairwise margin for `backhand-flick` vs `backhand-block`.
- Consider class-aware query heads or prototype margin constraints, but keep the official baseline config fixed at `lr=1e-3, bs=32, wd=1e-4` for fair comparison.

