# TT-PAMamba-v4 PartQuery Result Notes

## Setup

- Suite: `qc_upper_body_v4_partquery`
- Run: `qc600_upper_tt_pamamba_v4_partquery_fixed`
- Dataset: `ppq_hit_window_lab/artifacts/qc_window_datasets/qc_hit600ms_t40_dataset.json`
- Validation plan: `ppq_hit_window_lab/artifacts/qc_window_datasets/qc_fixed_val_video_ids_seed42.json`
- Joint set: `upper_hips`
- Model: `tt_pamamba_v4`
- Best checkpoint: epoch 7 of 60

## Overall Result

| model | accuracy | macro-f1 |
| --- | ---: | ---: |
| TCN upper-body 600ms/T40 baseline | 0.6880 | 0.6807 |
| TT-PAMamba-v4 PartQuery | 0.6446 | 0.6555 |

TT-PAMamba-v4 PartQuery does not surpass the current TCN baseline overall. It is stronger than the earlier upper-body TT-PAMamba-v2 fixed result, but the fixed-val baseline gap is still 2.53 macro-F1 points.

## Weak-Class Comparison

| class | TCN F1 | v4 F1 | delta |
| --- | ---: | ---: | ---: |
| backhand-topspin | 0.5366 | 0.5067 | -0.0299 |
| forehand-topspin | 0.4970 | 0.6193 | +0.1222 |
| forehand-lob | 0.5714 | 0.5319 | -0.0395 |

The main positive signal is forehand-topspin: recall rises from 0.5455 to 0.7922, and F1 improves by 12.2 points. Backhand-topspin does not improve, and forehand-lob is below the TCN result.

## Confusion-Matrix Notes

Compared with the TCN fixed-val confusion matrix:

- Forehand-topspin confused as forehand-drive or forehand-flick drops from 16 to 5 cases.
- Backhand-topspin confused as forehand-topspin remains 29 cases, so the largest topspin-side confusion is not solved.
- Forehand-lob confused as forehand-topspin is essentially unchanged, 16 to 17 cases.
- Backhand-flick is the largest new failure mode: 38 of 75 validation samples are predicted as backhand-block.

## Takeaway

The v4 design is a better main-model candidate than the previous full TT-PAMamba-v2 result because it recovers a meaningful forehand-topspin signal and uses a cleaner paper story: upper-body trajectory tokenization, part-level temporal Mamba, soft phase-query pooling, and cosine prototypes. As a competitive result, it is not yet enough to replace the TCN baseline because backhand-flick/backhand-block separation and backhand-topspin side confusion remain weak.
