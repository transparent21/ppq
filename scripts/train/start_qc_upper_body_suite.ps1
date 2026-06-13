param(
  [string]$Python = "D:\opt\module\software\anaconda\envs\openmmlab\python.exe",
  [string]$SuiteName = "qc_upper_body_suite_20260609",
  [int]$Epochs = 60,
  [int]$BatchSize = 32,
  [switch]$SkipSmoke
)

$ErrorActionPreference = "Stop"
$repo = Resolve-Path -LiteralPath (Join-Path $PSScriptRoot "..\..")
Set-Location $repo

Write-Host "[1/4] Verifying QC-derived window datasets"
$required = @(
  "ppq_hit_window_lab/artifacts/qc_window_datasets/qc_hit600ms_t40_dataset.json",
  "ppq_hit_window_lab/artifacts/qc_window_datasets/qc_hit800ms_t48_dataset.json",
  "ppq_hit_window_lab/artifacts/qc_window_datasets/qc_hit1000ms_t64_dataset.json",
  "ppq_hit_window_lab/artifacts/qc_window_datasets/qc_fixed_val_video_ids_seed42.json"
)
foreach ($path in $required) {
  if (-not (Test-Path -LiteralPath $path)) {
    throw "Missing required QC dataset artifact: $path"
  }
}

if (-not $SkipSmoke) {
  Write-Host "[2/4] Running upper-body smoke check"
  & $Python scripts/train/run_hit_window_experiment_suite.py `
    --suite qc_upper_body `
    --suite_name qc_upper_body_smoke `
    --limit_experiments 2 `
    --epochs 1 `
    --batch_size 8 `
    --num_workers 0 `
    --amp
} else {
  Write-Host "[2/4] Smoke check skipped"
}

Write-Host "[3/4] Running full upper-body QC suite"
& $Python scripts/train/run_hit_window_experiment_suite.py `
  --suite qc_upper_body `
  --suite_name $SuiteName `
  --resume_existing `
  --epochs $Epochs `
  --batch_size $BatchSize `
  --amp

Write-Host "[4/4] Summarizing upper-body QC results"
& $Python scripts/train/summarize_hit_window_experiments.py `
  --runs_root runs `
  --pattern "qc_upper_body_suite_*" `
  --output_dir ppq_hit_window_lab/artifacts/qc_upper_body_reports

Write-Host "Done. Reports: ppq_hit_window_lab/artifacts/qc_upper_body_reports"
