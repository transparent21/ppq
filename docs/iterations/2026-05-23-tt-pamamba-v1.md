# 2026-05-23 TT-PAMamba V1

## Goal

Implement a first usable version of TT-PAMamba for 2D table-tennis skeleton action recognition, based on the proposed phase-aware, dominant-arm-aware, kinematic Mamba design.

## Implemented

- Model entry: `--model tt_pamamba`
- Launch helper: `scripts/train/run_tt_pamamba.py`
- Input contract unchanged: `[B,T,18,3]` from the existing dataset loader.
- 2D kinematic lifting:
  - normalized x/y
  - confidence
  - velocity
  - speed
  - acceleration
  - bone vector
  - bone length
- Dominant-arm detection:
  - compares total right/left wrist motion inside each sequence
  - builds a per-sample dominant-arm adjacency bias
- Dominant-arm graph block:
  - fixed body graph
  - dominant-arm graph
  - small learnable graph residual
- Phase-aware MTI:
  - estimates a soft hit phase from wrist speed, elbow speed, and arm angle
  - injects `[t/T, t - t_hit, |t - t_hit|]` phase encoding
  - applies multi-scale temporal convolution
- Temporal modeling:
  - joint-level temporal scan
  - part-level temporal scan for dominant arm, torso, legs, both arms, and whole body
- Frequency branch:
  - FFT magnitude over shoulder/elbow/wrist velocity signals
  - lightweight MLP fusion

## Not Implemented Yet

- Masked joint modeling pretraining.
- Future wrist/elbow motion prediction.
- Contrastive pretraining.
- PoseC3D or heatmap teacher distillation.
- True external Mamba package integration. This version uses the repository's existing lightweight `MambaTemporalBlock` style module to avoid adding dependencies before validating the idea.

## Verification

- `py_compile` passed for model and training entry scripts.
- Random tensor forward passed:
  - input: `[2,48,18,3]`
  - output: `[2,7]`
  - all logits finite
- Real dataset batch forward passed:
  - input: `[4,64,18,3]`
  - output: `[4,7]`
  - all logits finite
- Smoke training passed:
  - command family: `tt_pamamba + stratified_group + 1 epoch`
  - output: `runs/skeleton_action_tt_pamamba_smoke_20260523`
  - best validation macro-F1: 0.4657

## Quality Notes

The smoke score is not a final benchmark. It used a small model (`d_model=64`, one spatial layer, one temporal layer) and only one epoch. It verifies correctness of implementation and training flow, not final model quality.

For a fair comparison against MST-GCN, run the default TT-PAMamba config for 60 epochs under `stratified_group`.
