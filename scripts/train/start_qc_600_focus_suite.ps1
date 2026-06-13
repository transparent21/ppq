param(
  [string]$Python = "D:\opt\module\software\anaconda\envs\openmmlab\python.exe",
  [string]$SuiteName = "qc_600_focus_suite_20260607",
  [int]$Epochs = 60,
  [int]$BatchSize = 32,
  [switch]$SkipSmoke
)

$ErrorActionPreference = "Stop"
$repo = Resolve-Path -LiteralPath (Join-Path $PSScriptRoot "..\..")
Set-Location $repo

Write-Host "[1/5] Archiving legacy experiment metadata"
& $Python scripts/train/archive_legacy_hit_window_experiments.py `
  --runs_root runs `
  --output_dir ppq_hit_window_lab/artifacts/legacy_experiment_archive_20260607

Write-Host "[2/5] Building QC-derived 600/800/1000ms datasets"
& $Python ppq_hit_window_lab/src/build_qc_window_variants.py `
  --base_dataset ppq_hit_window_lab/artifacts/hit800ms_t48_qc_final_drop088104_dataset.json `
  --output_root ppq_hit_window_lab/artifacts/qc_window_datasets

if (-not $SkipSmoke) {
  Write-Host "[3/5] Running smoke check"
  & $Python scripts/train/run_hit_window_experiment_suite.py `
    --suite qc_600_focus `
    --suite_name qc_600_focus_smoke `
    --limit_experiments 2 `
    --epochs 1 `
    --batch_size 8 `
    --num_workers 0 `
    --amp
} else {
  Write-Host "[3/5] Smoke check skipped"
}

Write-Host "[4/5] Running full QC 600ms-focus suite"
& $Python scripts/train/run_hit_window_experiment_suite.py `
  --suite qc_600_focus `
  --suite_name $SuiteName `
  --resume_existing `
  --epochs $Epochs `
  --batch_size $BatchSize `
  --amp

Write-Host "[5/5] Summarizing QC 600ms-focus results"
& $Python scripts/train/summarize_hit_window_experiments.py `
  --runs_root runs `
  --pattern "qc_600_focus_suite_*" `
  --output_dir ppq_hit_window_lab/artifacts/qc_600_focus_reports

Write-Host "Done. Reports: ppq_hit_window_lab/artifacts/qc_600_focus_reports"
