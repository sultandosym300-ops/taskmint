param([switch]$Deep, [switch]$ValidateOnly)
$ErrorActionPreference = 'Stop'
$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$pythonPath = Join-Path $projectRoot '.venv\Scripts\python.exe'
function Invoke-Checked([string]$Program, [string[]]$Arguments) {
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Command failed: $Program (exit $LASTEXITCODE)" }
}
if ($ValidateOnly) {
    foreach ($name in @('requirements.txt','requirements-deep.txt','frontend\out\index.html','backend\main.py')) {
        if (-not (Test-Path -LiteralPath (Join-Path $projectRoot $name))) { throw "Missing release file: $name" }
    }
    Write-Output 'Release inputs validated. No installation or downloads performed.'
    exit 0
}
Push-Location -LiteralPath $projectRoot
try {
    if (-not (Test-Path -LiteralPath $pythonPath)) {
        if (-not (Get-Command py -ErrorAction SilentlyContinue)) { throw 'Install Python 3.11 with the Windows launcher, then run this installer again.' }
        Invoke-Checked 'py' @('-3.11','-m','venv','.venv')
    }
    Invoke-Checked $pythonPath @('-m','pip','install','-r','requirements.txt')
    if ($Deep) {
        # Explicit CPU wheels: no CUDA toolkit or cloud GPU is required.
        Invoke-Checked $pythonPath @('-m','pip','install','torch==2.14.0','--index-url','https://download.pytorch.org/whl/cpu')
        Invoke-Checked $pythonPath @('-m','pip','install','-r','requirements-deep.txt')
    }
    Invoke-Checked $pythonPath @('-c','import fastapi,sklearn,mujoco,psutil; print("Local engine dependencies ready")')
    Write-Output 'Installed. Open Start TaskMint.cmd. Your models and accounts stay on this computer.'
} finally { Pop-Location }
