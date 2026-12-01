param(
    [ValidateSet('tests', 'verify-training', 'evaluator-smoke', 'freeze', 'evaluate', 'verify-evaluation', 'statistics', 'legacy')]
    [string]$From = 'tests',
    [int]$EvaluationWorkers = 0
)

$repo = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location -LiteralPath $repo
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$py = 'task_RL/.venv/Scripts/python.exe'
$logRoot = 'task_RL/artifacts/verification/RG05'
New-Item -ItemType Directory -Path $logRoot -Force | Out-Null

$evaluate = @('-u', 'task_RL/tools/evaluate_n5.py')
if ($EvaluationWorkers -gt 0) { $evaluate += @('--workers', $EvaluationWorkers) }
$stages = [ordered]@{
    'tests' = @('-m', 'pytest', '-c', 'task_RL/pyproject.toml', '-p', 'no:cacheprovider', 'task_RL/tests')
    'verify-training' = @('-u', 'task_RL/tools/verify_n5_training.py')
    'evaluator-smoke' = @('-u', 'task_RL/tools/check_n5_evaluator.py')
    'freeze' = @('-u', 'task_RL/tools/freeze_n5.py')
    'evaluate' = $evaluate
    'verify-evaluation' = @('-u', 'task_RL/tools/verify_n5_evaluation.py')
    'statistics' = @('-u', 'task_RL/tools/n5_statistics.py')
    'legacy' = @('-u', 'task_RL/tools/verify_n5_legacy.py')
}

$runStage = $false
foreach ($name in $stages.Keys) {
    if ($name -eq $From) { $runStage = $true }
    if (-not $runStage) { continue }
    $log = Join-Path $logRoot "$name.log"
    if (Test-Path -LiteralPath $log) {
        $log = Join-Path $logRoot "$name-$([DateTimeOffset]::UtcNow.ToUnixTimeSeconds()).log"
    }
    $arguments = $stages[$name]
    "Started $([DateTimeOffset]::UtcNow.ToString('o'))" | Set-Content -LiteralPath $log -Encoding utf8
    "Command $py -B $($arguments -join ' ')" | Add-Content -LiteralPath $log -Encoding utf8
    & $py -B @arguments 2>&1 | ForEach-Object {
        "$_" | Add-Content -LiteralPath $log -Encoding utf8
        "$_"
    }
    $code = $LASTEXITCODE
    "Finished $([DateTimeOffset]::UtcNow.ToString('o')) with exit $code" | Add-Content -LiteralPath $log -Encoding utf8
    if ($code -ne 0) { exit $code }
}
