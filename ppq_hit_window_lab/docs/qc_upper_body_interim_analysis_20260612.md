# QC Upper-Body Interim Analysis - 2026-06-12

## Current Status

The upper-body QC suite is mostly complete. The main results, window comparisons, and 600ms k-fold stability runs have finished successfully. The final TT-PAMamba-v2 ablation block was interrupted during the first unattended run, so it is currently being resumed with `num_workers=0`.

Current suite:

```text
runs/qc_upper_body_suite_20260609
```

Partial report:

```text
ppq_hit_window_lab/artifacts/qc_upper_body_reports_partial
```

Final report target after the resumed jobs finish:

```text
ppq_hit_window_lab/artifacts/qc_upper_body_reports
```

The active hypothesis is now stronger:

> Removing unreliable lower-body joints is beneficial for fine-grained table tennis stroke recognition. For the QC dataset, the best upper-body setting so far is 600ms/T40 with TCN.

## Completed Upper-Body Results

### 600ms/T40 Main Table

| Model | Accuracy | Macro-F1 | Best Epoch | Note |
|---|---:|---:|---:|---|
| TCN | 0.6880 | 0.6807 | 6 | Best single-split upper-body result |
| TSkel-Mamba | 0.6054 | 0.5891 | 8 | Competitive but below TCN |
| ST-GCN | 0.5517 | 0.5408 | 15 | Improved over full-body ST-GCN |
| TT-PAMamba-v1 | 0.5744 | 0.5248 | 26 | Weaker than full-body v1 on 600ms |
| MST-GCN | 0.4773 | 0.4726 | 11 | Weak on this split |
| TT-PAMamba-v2 | 0.4194 | 0.3746 | 36 | Full v2 remains unstable |

### Window Comparison

| Window / Control | Best Model | Best Macro-F1 | Interpretation |
|---|---|---:|---|
| Upper-body 600ms/T40 | TCN | 0.6807 | Best current single-split result |
| Upper-body 800ms/T48 | MST-GCN | 0.6054 | TCN drops to 0.5997; longer context appears noisier |
| Upper-body T64 control | TCN | 0.6108 | More temporal samples do not beat 600ms/T40 |

For the full-body QC suite, the best single-split result was `qc800_tcn_fixed` with Macro-F1 `0.6512`. The upper-body `qc600_upper_tcn_fixed` improves this to `0.6807`, a gain of `+0.0295`.

### 600ms/T40 K-Fold Stability

| Model | Mean Accuracy | Mean Macro-F1 | Std Macro-F1 | Interpretation |
|---|---:|---:|---:|---|
| TCN | 0.7205 | 0.6835 | 0.0828 | Best mean performance |
| TT-PAMamba-v1 | 0.7127 | 0.6528 | 0.0417 | Close to MST-GCN, more stable than TCN |
| MST-GCN | 0.7025 | 0.6521 | 0.0649 | Competitive under k-fold |
| TT-PAMamba-v2 | 0.6308 | 0.5800 | 0.0101 | Stable but clearly underpowered |

Compared with the full-body QC k-fold TCN mean Macro-F1 `0.6573`, upper-body TCN reaches `0.6835`, a gain of `+0.0262`.

## Per-Class Findings

For `qc600_upper_tcn_fixed`, per-class F1 is:

| Class | F1 |
|---|---:|
| backhand-block | 0.8434 |
| backhand-flick | 0.8974 |
| backhand-topspin | 0.5366 |
| forehand-drive | 0.7677 |
| forehand-flick | 0.6517 |
| forehand-lob | 0.5714 |
| forehand-topspin | 0.4970 |

The most important improvement is `forehand-lob`: full-body 600ms TCN previously had F1 near zero for this class, while upper-body 600ms TCN reaches `0.5714`. This strongly supports the idea that unreliable lower-body joints were injecting class-specific noise.

Remaining weak points are `forehand-topspin` and `backhand-topspin`, which are still confused with related forehand/backhand stroke families. This suggests the next model improvement should target swing trajectory and phase localization rather than adding lower-body context.

## TT-PAMamba Interpretation

TT-PAMamba-v1 does not benefit from upper-body filtering as much as TCN:

| Setting | Full-Body Macro-F1 | Upper-Body Macro-F1 | Change |
|---|---:|---:|---:|
| 600ms/T40 TT-PAMamba-v1 | 0.6038 | 0.5248 | -0.0790 |
| 800ms/T48 TT-PAMamba-v1 | 0.5650 | 0.5905 | +0.0255 |
| T64 control TT-PAMamba-v1 | 0.6277 | 0.5084 | -0.1193 |

This means the current TT-PAMamba design is not yet aligned with the upper-body representation. The model modules that should help fine-grained table tennis recognition are probably too heavy or too sensitive to the reduced skeleton graph. In particular:

- The v2 full model remains poor on fixed split and k-fold.
- The v1 model is competitive in k-fold but not best.
- The strongest current story is not "TT-PAMamba beats all baselines"; it is "QC plus upper-body skeleton filtering gives a much stronger benchmark, and simple temporal models become very strong."

## Pending Runs

The resumed jobs are completing the remaining upper-body TT-PAMamba-v2 ablations:

| Run | Status at interim |
|---|---|
| `qc600_upper_v2_ablate_baseline_fixed` | complete |
| `qc600_upper_v2_ablate_kin_residual_fixed` | resumed, in progress |
| `qc600_upper_v2_ablate_graph_gate_fixed` | pending |
| `qc600_upper_v2_ablate_phase_prior_fixed` | pending |
| `qc600_upper_v2_ablate_part_scan_fixed` | pending |
| `qc600_upper_v2_ablate_full_fixed` | pending |

These runs matter for diagnosing v2, but they are unlikely to change the main empirical conclusion unless `phase_prior` becomes unexpectedly strong.

## Recommended Next Steps

1. Let the resumed ablation jobs finish and regenerate the final `qc_upper_body_reports`.
2. Promote `Upper-body 600ms/T40 + TCN` to the current strongest baseline and main-window result.
3. Add a compact "full-body vs upper-body" paper table with matched windows and models.
4. Redesign TT-PAMamba-light around the successful signal:
   - use upper-body only,
   - simplify graph modeling,
   - keep phase prior,
   - reduce or remove heavy v2 residual gates,
   - explicitly optimize forehand/backhand topspin separation.
5. Do not spend much more training budget on full TT-PAMamba-v2 in its current form unless ablation results reveal a strong isolated component.
