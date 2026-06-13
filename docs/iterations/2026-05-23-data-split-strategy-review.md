# 2026-05-23 Data Split Strategy Review

## Context

The dataset has 2,957 skeleton action samples from 104 videos and 7 action classes. Each `video_id` maps to a single action class. If clips from the same video appear in both train and validation sets, validation metrics can be inflated because the model sees the same capture conditions, player, camera, and motion style during training.

## Dataset Notes

- Annotation file: `ppq_tcn_dataset/annotations/dataset.json`
- Skeleton files: `ppq_tcn_dataset/raw_data/frames/segments/<video_id>/<segment_id>/skeleton_sequence.json`
- Class distribution is roughly balanced by sample count: 384-442 samples per class.
- Video distribution is not balanced: videos range from 2 to 200 samples.
- No duplicate `(video_id, segment_id, skeleton_path)` entries were found.
- No multi-label videos were found, so `video_id` is a valid leakage-prevention group key.

## Strategy Assessment

| Strategy | Keep? | Verdict | Reason |
|---|---:|---|---|
| `random` | Yes | Not valid for final reporting | Splits by sample. With seed 42, 96 videos overlap train and validation, covering 2,908 samples. This leaks video identity and makes scores optimistic. |
| `stratified` | Yes | Not valid for final reporting | Preserves class ratio but still splits by sample. With seed 42, 98 videos overlap train and validation, covering 2,920 samples. The high previous macro-F1 is likely inflated. |
| `group_random` | Yes | Valid but unstable | Prevents video leakage, but because each video has only one class and video sizes are uneven, the validation set can miss classes. With seed 42, class 3 is absent from validation. |
| `group_kfold` | Yes | Better estimate, current implementation unstable | Prevents leakage across folds, but the current group assignment is not class-stratified. Several folds miss class 3, and fold metrics vary heavily. |
| `fixed_videos` with `validation_least_sample_plan.json` | Yes | Valid but too small | Prevents leakage and includes all classes, but validation has only 117 samples. Some classes have only 3-9 validation samples, so metrics are noisy. |
| `fixed_videos` with `validation_group_stratified_20pct_plan.json` | Yes | Recommended current strategy | Prevents leakage and keeps a much more representative validation set: 553 samples from 19 videos, with near-20% class coverage where the raw video distribution allows it. |

## Recommended Strategy

Use fixed video-level validation with:

`ppq_tcn_dataset/annotations/validation_group_stratified_20pct_plan.json`

This keeps the current training code unchanged while enforcing the rule that no `video_id` can appear in both train and validation. It also avoids the biggest weakness of the older least-sample fixed split.

## Known Limitations

- Class 3 (`forehand-drive`) has only 3 videos: 200, 175, and 45 samples. A 20% video-level validation split cannot be both perfectly balanced and close to 20%; the selected 45-sample video is the least disruptive option.
- The current `group_random` and `group_kfold` implementations are group-safe but not class-stratified. A future code change should add a `stratified_group` split method or use a stratified group k-fold algorithm.
- Previous `random` and `stratified` runs should be treated as leakage baselines only, not as reliable generalization scores.

## Core Changes This Iteration

- Added `ppq_tcn_dataset/annotations/validation_group_stratified_20pct_plan.json`.
- Added this iteration log directory under `docs/iterations`.
- Chose the new fixed video-level plan as the primary training strategy for the next run.
- Added code-level split methods: `stratified_group` and `stratified_group_kfold`, so future runs do not need a hand-maintained fixed validation plan.

## Training Result

Command family: `fixed_videos + validation_group_stratified_20pct_plan.json + mstgcn`

Output directory:

`runs/skeleton_action_mstgcn_group_stratified_fixed_60ep_20260523`

Best validation result:

- Best epoch: 59
- Validation accuracy: 0.4665
- Validation macro-F1: 0.4377
- Training accuracy at best epoch: 0.9247
- Training macro-F1 at best epoch: 0.9245

Interpretation:

The result is far lower than previous sample-level `random` / `stratified` results around 0.90 macro-F1, which supports the concern that those splits were inflated by video leakage. The large train/validation gap also suggests the current model can memorize training videos more easily than it generalizes to unseen videos.

## Follow-up Implementation

The training code now supports:

- `--split_method stratified_group`: chooses validation groups within each label to approximate `--val_ratio` while preventing group overlap.
- `--split_method stratified_group_kfold`: assigns groups to K folds within each label, balancing per-label sample counts as much as possible while preventing group overlap.

Both methods use `--group_key video_id` by default. They require each group to contain one label; if a video contains multiple labels, the script raises an error instead of silently producing an ambiguous split.
