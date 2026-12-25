param([string]$Python=$env:SMARTMINE_PYTHON)
$ErrorActionPreference="Stop"
if (-not $Python) { $Python = "python" }
$env:OMP_NUM_THREADS="1"
$env:OPENBLAS_NUM_THREADS="1"
$env:MKL_NUM_THREADS="1"
& $Python -I -B "$PSScriptRoot/server.py"
if ($LASTEXITCODE) {throw "Demo did not start or terminated unexpectedly"}
