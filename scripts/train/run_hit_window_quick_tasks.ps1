param(
  [ValidateSet("audit", "summary", "plan", "main", "ablation", "data", "kfold", "all")]
  [string]$Task = "audit",
  [int]$Epochs = 60,
  [int]$BatchSize = 32,
  [string]$SuiteName = ""
)

$ErrorActionPreference = "Stop"
$Python = "D:\opt\module\software\anaconda\envs\openmmlab\python.exe"
$Root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $Root

if ($SuiteName -eq "") {
  $stamp = Get-Date -Format "yyyyMMdd_HHmmss"
  $SuiteName = "hit_window_suite_${Task}_${stamp}"
}

if ($Task -eq "audit") {
  & $Python scripts/train/audit_hit_window_experiment_state.py --target_epochs $Epochs --output_dir ppq_hit_window_lab/artifacts/experiment_reports
  exit $LASTEXITCODE
}

if ($Task -eq "summary") {
  & $Python scripts/train/summarize_hit_window_experiments.py --runs_root runs --pattern "hit_window_suite_*" --include_existing runs/mstgcn_hit800ms_t48_stratified_group --output_dir ppq_hit_window_lab/artifacts/experiment_reports
  exit $LASTEXITCODE
}

if ($Task -eq "plan") {
  & $Python scripts/train/plan_hit_window_next_runs.py --target_epochs $Epochs --output_dir ppq_hit_window_lab/artifacts/experiment_reports
  exit $LASTEXITCODE
}

& $Python scripts/train/run_hit_window_experiment_suite.py `
  --suite $Task `
  --suite_name $SuiteName `
  --resume_existing `
  --reuse_run mstgcn_hit800ms_t48_stratified_group `
  --epochs $Epochs `
  --batch_size $BatchSize `
  --amp
