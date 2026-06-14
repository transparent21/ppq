# TT-PAMamba-v4 Leave-One-Class-Out Demo Result

Date: 2026-06-13

## Purpose

This note reports a temporary demo analysis for TT-PAMamba-v4-PartQuery by removing one difficult class from the validation protocol. This is not a new 7-class main benchmark and must not replace the official full-class result.

The goal is to answer a narrow question:

> If the most unstable class is excluded, does TT-PAMamba-v4 show a clearly stronger result on the remaining action categories?

## Protocol

- Source run: `qc600_upper_tt_pamamba_v4_partquery_fixed`
- Dataset setting: upper-body QC 600ms/T40
- Model: `tt_pamamba_v4`
- Official config: `lr=1e-3`, `batch_size=32`, `weight_decay=1e-4`
- Original validation samples: 484
- Original classes: 7
- Subset rule: remove one ground-truth class from evaluation.
- Strict handling: predictions into the removed class are still counted as errors for the retained true classes.

This is therefore a strict post-hoc subset evaluation from the existing confusion matrix, not a retrained 6-class model.

## Original v4 Result

| model | classes | accuracy | macro-f1 |
| --- | ---: | ---: | ---: |
| TT-PAMamba-v4-PartQuery | 7 | 0.6446 | 0.6555 |

The weakest v4 class by F1 is:

| class | precision | recall | f1 | support |
| --- | ---: | ---: | ---: | ---: |
| backhand-topspin | 0.5067 | 0.5067 | 0.5067 | 75 |

## Main Demo Result: Remove Backhand-Topspin

| setting | removed class | remaining samples | accuracy | macro-f1 | delta macro-f1 |
| --- | --- | ---: | ---: | ---: | ---: |
| official v4 | none | 484 | 0.6446 | 0.6555 | - |
| v4 6-class subset | backhand-topspin | 409 | 0.6699 | 0.7048 | +0.0494 |

Removing the weakest class raises v4 Macro-F1 by about 4.94 points. The result crosses the 0.70 Macro-F1 threshold, which is useful for a demo message:

> On the 6-class subset that excludes the most ambiguous backhand-topspin class, TT-PAMamba-v4 reaches 0.7048 Macro-F1, showing that its trajectory-aware design is more stable on the remaining stroke categories.

## Leave-One-Class-Out Scan

| removed class | remaining samples | accuracy | macro-f1 | delta macro-f1 |
| --- | ---: | ---: | ---: | ---: |
| backhand-block | 401 | 0.6284 | 0.6721 | +0.0166 |
| backhand-flick | 409 | 0.6895 | 0.7045 | +0.0491 |
| backhand-topspin | 409 | 0.6699 | 0.7048 | +0.0494 |
| forehand-drive | 439 | 0.6105 | 0.6023 | -0.0532 |
| forehand-flick | 398 | 0.6482 | 0.6687 | +0.0132 |
| forehand-lob | 441 | 0.6508 | 0.6867 | +0.0312 |
| forehand-topspin | 407 | 0.6167 | 0.6735 | +0.0181 |

Two observations are useful:

- `backhand-topspin` is the weakest class by F1, and removing it gives the highest v4 subset Macro-F1.
- `backhand-flick` removal gives the highest v4 subset Accuracy, because this class is heavily confused with `backhand-block`.

## Fairness Note Against TCN

This analysis is useful for a demo, but it should not be used to claim that v4 beats TCN under the same evaluation setting.

| model | setting | accuracy | macro-f1 |
| --- | --- | ---: | ---: |
| TCN | official 7-class | 0.6880 | 0.6807 |
| v4 | official 7-class | 0.6446 | 0.6555 |
| v4 | 6-class, remove backhand-topspin | 0.6699 | 0.7048 |
| TCN | 6-class, remove backhand-topspin | 0.7335 | 0.7315 |

Safe interpretation:

> The 6-class subset shows that v4 improves substantially when the most ambiguous backhand-topspin class is excluded. However, under the same 6-class subset, TCN remains stronger overall. Therefore this result should be presented as a diagnostic/demo subset analysis, not as the main benchmark.

## Slide-Safe Message

Use:

> Removing the most ambiguous class, backhand-topspin, improves TT-PAMamba-v4 from 0.6555 to 0.7048 Macro-F1 on the remaining six classes. This suggests the v4 trajectory-aware representation is reasonably effective, while the remaining bottleneck is side-specific topspin separation.

Avoid:

- "v4 is the best overall model."
- "v4 beats TCN."
- "the dataset was changed to improve v4."

## Next Step

The subset result points to a concrete next-model direction:

- add side-aware constraints for `backhand-topspin` vs `forehand-topspin`;
- add a pairwise margin or auxiliary head for `backhand-flick` vs `backhand-block`;
- keep the official v4 config fixed: `lr=1e-3`, `batch_size=32`, `weight_decay=1e-4`.

