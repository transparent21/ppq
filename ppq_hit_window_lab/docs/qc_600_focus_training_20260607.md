# QC 600ms Focus Training Plan

Date: 2026-06-07

## Goal

Use the manually QC-ed hit-window sample set as the new baseline and rebuild three comparable window datasets:

- `qc_hit600ms_t40_dataset.json`
- `qc_hit800ms_t48_dataset.json`
- `qc_hit1000ms_t64_dataset.json`

The training budget is focused on `600ms/T40`, while `800ms/T48` and `1000ms/T64` remain window-strategy controls.

## Commands

Archive old experiment metadata first:

```powershell
D:\opt\module\software\anaconda\envs\openmmlab\python.exe scripts/train/archive_legacy_hit_window_experiments.py --runs_root runs --output_dir ppq_hit_window_lab/artifacts/legacy_experiment_archive_20260607
```

Build QC-derived window datasets:

```powershell
D:\opt\module\software\anaconda\envs\openmmlab\python.exe ppq_hit_window_lab/src/build_qc_window_variants.py --base_dataset ppq_hit_window_lab/artifacts/hit800ms_t48_qc_final_drop088104_dataset.json --output_root ppq_hit_window_lab/artifacts/qc_window_datasets
```

Run a smoke check:

```powershell
D:\opt\module\software\anaconda\envs\openmmlab\python.exe scripts/train/run_hit_window_experiment_suite.py --suite qc_600_focus --suite_name qc_600_focus_smoke --limit_experiments 2 --epochs 1 --batch_size 8 --num_workers 0 --amp
```

Run the full unattended suite:

```powershell
D:\opt\module\software\anaconda\envs\openmmlab\python.exe scripts/train/run_hit_window_experiment_suite.py --suite qc_600_focus --suite_name qc_600_focus_suite_20260607 --resume_existing --epochs 60 --batch_size 32 --amp
```

Summarize:

```powershell
D:\opt\module\software\anaconda\envs\openmmlab\python.exe scripts/train/summarize_hit_window_experiments.py --runs_root runs --pattern "qc_600_focus_suite_*" --output_dir ppq_hit_window_lab/artifacts/qc_600_focus_reports
```

## Priority

If time is limited, use this order:

1. QC-derived dataset build
2. 600ms main table
3. 800ms/1000ms key controls
4. 600ms kfold
5. 600ms TT-PAMamba-v2 ablation

## Acceptance

Every formal run should contain:

- `history.json`
- `best.pt`
- `best_confusion_matrix.csv`
- `dataset_meta.json`

The final report should contain QC-specific sections in `paper_tables.md`.
