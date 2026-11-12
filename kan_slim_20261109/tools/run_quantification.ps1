param(
    [string]$RunId = '',
    [string]$Config = 'pipeline/configs/interpretability/w_quantitative.yaml'
)

$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$pythonPath = Join-Path $projectRoot '.venv/python.exe'
if (-not (Test-Path -LiteralPath $pythonPath)) {
    $pythonPath = Join-Path $projectRoot '.venv/Scripts/python.exe'
}
if (-not (Test-Path -LiteralPath $pythonPath)) {
    throw 'Project Python is missing. See docs/quantification_pipeline.md for environment setup.'
}
$env:MPLCONFIGDIR = Join-Path $projectRoot '.cache/matplotlib'
$env:PYTHONUTF8 = '1'
$arguments = @('-u', (Join-Path $projectRoot 'pipeline/src/05_interpretability.py'), '--config', $Config)
if ($RunId) { $arguments += @('--run-id', $RunId) }
& $pythonPath @arguments
if ($LASTEXITCODE -ne 0) { throw "Quantification failed with exit code $LASTEXITCODE. See the run manifest." }
