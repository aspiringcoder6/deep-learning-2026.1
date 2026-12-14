<#
.SYNOPSIS
Install and verify a CUDA-enabled PyTorch build in the essay training Conda environment.
.DESCRIPTION
Uses conda run instead of relying on conda activate or the shell's python PATH.
Does not start training. Use -DryRun to check the actual encoder after setup.
#>
[CmdletBinding()]
param(
    [string]$EnvName = 'essay-contextual',
    [string]$WheelPath,
    [ValidateSet('laptop','nli-frozen','gpu')]
    [string]$Preset = 'nli-frozen',
    [switch]$CheckOnly,
    [switch]$DryRun
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
if ($CheckOnly -and $DryRun) { throw 'Choose either -CheckOnly or -DryRun.' }

$projectRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$requirements = Join-Path $projectRoot 'requirements-contextual.txt'
$checkScript = Join-Path $projectRoot 'scripts/check_contextual_cuda.py'
$downloadScript = Join-Path $projectRoot 'scripts/download_contextual_torch.py'
$conda = Get-Command conda.exe -ErrorAction SilentlyContinue | Select-Object -First 1
if (-not $conda) {
    throw 'conda.exe is not on PATH. Open a Miniconda terminal and run this script again.'
}
$condaExe = $conda.Source
$torchVersion = '2.11.0+cu126'
$torchIndex = 'https://download.pytorch.org/whl/cu126'

function Invoke-EnvPython {
    param([Parameter(Mandatory)][string[]]$PythonArguments)
    & $condaExe run -n $EnvName --no-capture-output python @PythonArguments
    if ($LASTEXITCODE -ne 0) {
        throw "Python command in Conda environment '$EnvName' failed (exit $LASTEXITCODE). See the error above."
    }
}

function Invoke-Retry {
    param([Parameter(Mandatory)][scriptblock]$Operation)
    for ($attempt = 1; $attempt -le 3; $attempt++) {
        try {
            & $Operation
            return
        } catch {
            if ($attempt -eq 3) { throw }
            $delay = 8 * $attempt
            Write-Warning "Installation attempt $attempt failed. Retrying after $delay seconds; the CUDA wheel is retained."
            Start-Sleep -Seconds $delay
        }
    }
}

# Use project-local, Git-ignored storage, not the typically small system drive.
# These process environment variables are inherited by conda, pip and the dry run.
if (!$CheckOnly) {
    $installRoot = Join-Path $projectRoot 'outputs/contextual-install'
    $wheelhouse = Join-Path $installRoot 'wheelhouse'
    $tempRoot = Join-Path $installRoot 'temp'
    $pipCache = Join-Path $installRoot 'pip-cache'
    $hfHome = Join-Path $installRoot 'huggingface'
    foreach ($dir in @($installRoot,$wheelhouse,$tempRoot,$pipCache,$hfHome)) {
        New-Item -ItemType Directory -Path $dir -Force | Out-Null
    }
    $env:TEMP = $tempRoot
    $env:TMP = $tempRoot
    $env:TMPDIR = $tempRoot
    $env:PIP_CACHE_DIR = $pipCache
    $env:HF_HOME = $hfHome
    $env:HF_HUB_CACHE = Join-Path $hfHome 'hub'
    if (Test-Path Env:TRANSFORMERS_CACHE) { $env:TRANSFORMERS_CACHE = $env:HF_HUB_CACHE }
    Write-Host "Wheel downloads, pip temp/cache and Hugging Face cache: $installRoot"
}

Write-Host "Checking Conda environment '$EnvName' (not the shell's default Python)..."
Invoke-EnvPython -PythonArguments @($checkScript,'--mode','environment')

# Retain a suitable CUDA build if the selected environment already has one.
& $condaExe run -n $EnvName --no-capture-output python $checkScript --mode probe
$hasCuda = ($LASTEXITCODE -eq 0)

if ($CheckOnly) {
    if (!$hasCuda) { throw "CUDA PyTorch is not ready in '$EnvName'. Run this script without -CheckOnly." }
    Write-Host 'CUDA PyTorch check passed.'
    exit 0
}

if (!$hasCuda) {
    Write-Host "Installing official PyTorch CUDA 12.6 wheel ($torchVersion)..."
    try {
        if ($WheelPath) {
            $wheel = (Resolve-Path -LiteralPath $WheelPath).Path
            Invoke-EnvPython -PythonArguments @($downloadScript,'--verify-local',$wheel)
        } else {
            $wheelOutput = & $condaExe run -n $EnvName --no-capture-output python $downloadScript --name-only
            if ($LASTEXITCODE -ne 0) { throw 'Could not determine the correct Windows CUDA wheel.' }
            $wheelName = $wheelOutput | Where-Object { $_ -match '^torch-2\.11\.0\+cu126-cp(311|312|313)-cp(311|312|313)-win_amd64\.whl$' } | Select-Object -Last 1
            if (!$wheelName) {
                throw 'Could not determine the correct Windows CUDA wheel.'
            }
            $wheel = Join-Path $wheelhouse (([string]$wheelName).Trim())
            # Download outside pip's temporary unpack area, verify the official
            # index hash, and reuse a verified file or resumable .part file.
            try {
                Invoke-EnvPython -PythonArguments @($downloadScript,'--wheel-dir',$wheelhouse)
            } catch {
                # If curl/index access fails before a file is created (e.g. a
                # proxy only works with pip), still stage through pip on D:.
                # Never discard or repeat a resumable download.
                if ((Test-Path -LiteralPath $wheel) -or (Test-Path -LiteralPath "$wheel.part")) { throw }
                Write-Warning 'Direct download failed before saving a wheel; trying staged pip download on the project drive.'
                Invoke-EnvPython -PythonArguments @('-m','pip','download','--no-deps','--timeout','120','--dest',$wheelhouse,'--index-url',$torchIndex,"torch==$torchVersion")
                Invoke-EnvPython -PythonArguments @($downloadScript,'--verify-local',$wheel)
            }
        }
        # Install the persistent file, not a temporary URL download. If an
        # antivirus/process briefly locks it, wait and retry from the same file.
        Invoke-Retry -Operation { Invoke-EnvPython -PythonArguments @('-m','pip','install','--timeout','120',$wheel) }
    } catch {
        Write-Host 'CUDA installation failed. Any completed wheel or partial download has been retained on the project drive.'
        Write-Host 'Rerun this script to resume or reuse it. Alternatively download the matching wheel from:'
        Write-Host "$torchIndex/torch/"
        Write-Host 'Then rerun this script with -WheelPath C:\path\to\torch-2.11.0+cu126-cp312-cp312-win_amd64.whl'
        throw
    }
}

Write-Host 'Installing contextual AES dependencies (without upgrading the selected PyTorch)...'
Invoke-Retry -Operation { Invoke-EnvPython -PythonArguments @('-m','pip','install','--timeout','120','-r',$requirements) }

Invoke-EnvPython -PythonArguments @($checkScript,'--mode','verify')

if ($DryRun) {
    Write-Host 'Checking the real contextual encoder (no optimizer updates or training)...'
    Invoke-EnvPython -PythonArguments @((Join-Path $projectRoot 'scripts/train_contextual_aes.py'),'--preset',$Preset,'--device','cuda','--dry-run')
}

Write-Host "Ready. Start training from the project root with:"
Write-Host "`$env:HF_HOME = '$hfHome'"
Write-Host "`$env:HF_HUB_CACHE = '$env:HF_HUB_CACHE'"
Write-Host "conda run -n $EnvName --no-capture-output python scripts/train_contextual_aes.py --preset $Preset --device cuda"
