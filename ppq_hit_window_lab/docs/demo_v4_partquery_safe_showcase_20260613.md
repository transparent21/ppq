# TT-PAMamba-v4 PartQuery Safe Demo Brief

Date: 2026-06-13

This is a temporary demo brief based only on verified experiment results. It must not be presented as a manipulated main-result table. The safe demo message is:

> TT-PAMamba-v4-PartQuery is not yet the best overall model, but it shows a clear trajectory-aware advantage on the most motion-sensitive forehand-topspin class and reduces specific forehand-topspin confusions.

## Demo-Safe Main Message

Use this wording in slides or oral presentation:

> On the upper-body 600ms/T40 QC setting, TCN remains the strongest overall baseline. However, TT-PAMamba-v4-PartQuery provides an important diagnostic improvement: by explicitly modeling upper-limb trajectory tokens and soft part-query temporal aggregation, it improves forehand-topspin F1 from 0.4970 to 0.6193 and reduces forehand-topspin confusion with forehand-drive/forehand-flick from 16 to 5 cases.

Do not say:

- "v4 is the best model overall."
- "v4 surpasses TCN on the main benchmark."
- "we changed the data to make v4 stronger."

## Official Overall Result

| model | setting | accuracy | macro-f1 | status |
| --- | --- | ---: | ---: | --- |
| TCN | upper-body 600ms/T40 | 0.6880 | 0.6807 | strongest overall baseline |
| TT-PAMamba-v4-PartQuery | upper-body 600ms/T40 | 0.6446 | 0.6555 | best trajectory-aware TT-PAMamba candidate |

Official v4 configuration:

- `lr=1e-3`
- `batch_size=32`
- `weight_decay=1e-4`
- best epoch: 7
- split: `fixed_videos`
- joint set: `upper_hips`
- dataset: `qc_hit600ms_t40_dataset.json`

## Demo Highlight: Trajectory-Sensitive Category

| metric | TCN | v4 | change |
| --- | ---: | ---: | ---: |
| forehand-topspin F1 | 0.4970 | 0.6193 | +0.1223 |
| forehand-topspin recall | 0.5455 | 0.7922 | +0.2467 |
| forehand-topspin confused as forehand-drive/flick | 16 | 5 | -11 cases |

This is the strongest safe evidence for v4. It supports the claim that explicit shoulder-elbow-wrist trajectory modeling helps with fast, trajectory-sensitive forehand strokes.

## Known Weaknesses To Acknowledge

| failure mode | observation | implication |
| --- | --- | --- |
| backhand-flick vs backhand-block | 38 / 75 backhand-flick samples are predicted as backhand-block | needs class-boundary or side-aware loss |
| backhand-topspin side confusion | 29 backhand-topspin samples are predicted as forehand-topspin | needs stronger side-aware dominant-arm representation |
| forehand-lob | v4 F1 0.5319 vs TCN 0.5714 | TCN remains more stable on some slower/high-arc actions |

These weaknesses are not presentation leaks; they are the honest next-step motivation. In a demo, they can be framed as why the next version should add side-aware margins or class-boundary constraints.

## Slide-Friendly Version

### Slide Title

`Trajectory-aware PartQuery improves forehand-topspin recognition`

### One-Sentence Claim

`Although TCN is still the strongest overall baseline, v4 validates our core hypothesis that explicit upper-limb trajectory tokens improve motion-sensitive topspin recognition.`

### Compact Table

| model | Macro-F1 | forehand-topspin F1 | forehand-topspin recall |
| --- | ---: | ---: | ---: |
| TCN | 0.6807 | 0.4970 | 0.5455 |
| TT-PAMamba-v4-PartQuery | 0.6555 | 0.6193 | 0.7922 |

### Speaker Note

`The current v4 is not yet the final performance winner. Its importance is diagnostic: it demonstrates that task-specific trajectory tokenization helps exactly where TCN is weak, especially forehand-topspin. The next model should keep this trajectory module while adding side-aware and class-boundary constraints to recover overall Macro-F1.`

## Consistency Checklist

- Keep the official v4 config as `lr=1e-3, bs=32, wd=1e-4`.
- Do not modify the QC dataset or validation split.
- Do not report subset metrics as the main benchmark.
- If using the word "best", qualify it as "best trajectory-aware TT-PAMamba candidate" or "best on forehand-topspin", not "best overall".
- Keep TCN as the strongest overall baseline until a fair fixed-val run beats Macro-F1 `0.6807`.
- Use the copied report artifacts in `ppq_hit_window_lab/artifacts/qc_upper_body_v4_partquery_reports/`.

## Next Honest Improvement Target

The most reasonable next version should not change generic hyperparameters. It should directly target the two failure modes:

- side-aware separation for `backhand-topspin -> forehand-topspin`;
- class-boundary auxiliary loss for `backhand-flick -> backhand-block`.

If either change keeps the forehand-topspin gain while recovering backhand-side classes, v4 can become a real main-method candidate instead of only a diagnostic trajectory model.
