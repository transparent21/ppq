param(
  [string]$SuiteName = "",
  [int]$Epochs = 60,
  [int]$BatchSize = 32,
  [switch]$NoPrepareData
)

$ErrorActionPreference = "Stop"
$Python = "D:\opt\module\software\anaconda\envs\openmmlab\python.exe"
$Root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $Root

if ($SuiteName -eq "") {
  $stamp = Get-Date -Format "yyyyMMdd_HHmmss"
  $SuiteName = "hit_window_suite_${stamp}"
}

$LogDir = "ppq_hit_window_lab\artifacts\logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$Stdout = Join-Path $LogDir "$SuiteName.stdout.log"
$Stderr = Join-Path $LogDir "$SuiteName.stderr.log"
$PidFile = Join-Path $LogDir "$SuiteName.pid"

$ArgsList = @(
  "scripts/train/run_hit_window_experiment_suite.py",
  "--suite", "all",
  "--suite_name", $SuiteName,
  "--resume_existing",
  "--reuse_run", "mstgcn_hit800ms_t48_stratified_group",
  "--epochs", "$Epochs",
  "--batch_size", "$BatchSize",
  "--amp"
)
if (-not $NoPrepareData) {
  $ArgsList = @("scripts/train/run_hit_window_experiment_suite.py", "--prepare_data_windows") + $ArgsList[1..($ArgsList.Count - 1)]
}

$Process = Start-Process -FilePath $Python `
  -ArgumentList $ArgsList `
  -WorkingDirectory $Root `
  -WindowStyle Hidden `
  -RedirectStandardOutput $Stdout `
  -RedirectStandardError $Stderr `
  -PassThru
$Process.Id | Set-Content -LiteralPath $PidFile -Encoding UTF8

$SummaryScript = Join-Path $LogDir "$SuiteName.summary_after.ps1"
$SummaryStdout = Join-Path $LogDir "$SuiteName.summary_after.stdout.log"
$SummaryStderr = Join-Path $LogDir "$SuiteName.summary_after.stderr.log"
@"
Wait-Process -Id $($Process.Id)
& '$Python' 'scripts/train/summarize_hit_window_experiments.py' --runs_root runs --pattern 'hit_window_suite_*' --include_existing runs/mstgcn_hit800ms_t48_stratified_group --output_dir ppq_hit_window_lab/artifacts/experiment_reports
& '$Python' 'scripts/train/audit_hit_window_experiment_state.py' --target_epochs $Epochs --output_dir ppq_hit_window_lab/artifacts/experiment_reports
& '$Python' 'scripts/train/plan_hit_window_next_runs.py' --target_epochs $Epochs --output_dir ppq_hit_window_lab/artifacts/experiment_reports
"@ | Set-Content -LiteralPath $SummaryScript -Encoding UTF8

$Watcher = Start-Process -FilePath "powershell.exe" `
  -ArgumentList @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $SummaryScript) `
  -WorkingDirectory $Root `
  -WindowStyle Hidden `
  -RedirectStandardOutput $SummaryStdout `
  -RedirectStandardError $SummaryStderr `
  -PassThru
$Watcher.Id | Set-Content -LiteralPath (Join-Path $LogDir "$SuiteName.summary_after.pid") -Encoding UTF8

Write-Output "Started suite $SuiteName"
Write-Output "Main PID: $($Process.Id)"
Write-Output "Summary watcher PID: $($Watcher.Id)"
Write-Output "Stdout: $Stdout"
Write-Output "Stderr: $Stderr"
