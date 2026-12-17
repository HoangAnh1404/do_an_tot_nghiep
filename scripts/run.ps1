param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]] $PipelineArguments
)
$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$PythonExecutable = 'D:\Code\envs\changeformer\python.exe'
if (-not (Test-Path -LiteralPath $PythonExecutable)) {
    throw "Python interpreter missing: $PythonExecutable"
}
Push-Location -LiteralPath $ProjectRoot
try {
    & $PythonExecutable -m src.urbanchange @PipelineArguments
    if ($LASTEXITCODE -ne 0) { throw "Pipeline exited with code $LASTEXITCODE" }
} finally {
    Pop-Location
}
