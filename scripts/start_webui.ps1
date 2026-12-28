param(
    [string]$GptSovitsDir = $env:GPT_SOVITS_DIR,
    [string]$PythonExe = $env:PYTHON_EXE,
    [string]$BindHost = "127.0.0.1",
    [int]$Port = 7866
)

$env:NO_PROXY = "127.0.0.1,localhost"
$env:PYTHONUNBUFFERED = "1"
$RootDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path

if (-not $PythonExe) {
    $candidates = @(
        (Join-Path $RootDir "GPT-SoVITS\.venv\Scripts\python.exe"),
        (Join-Path $RootDir "..\GPT-SoVITS\.venv\Scripts\python.exe"),
        (Join-Path $RootDir "..\05_gpt_sovits\.venv\Scripts\python.exe")
    )
    foreach ($c in $candidates) {
        if (Test-Path $c) { $PythonExe = (Resolve-Path $c).Path; break }
    }
    if (-not $PythonExe) { $PythonExe = "python" }
}

$argsList = @((Join-Path $RootDir "app.py"), "--host", $BindHost, "--port", $Port)
if ($GptSovitsDir) { $argsList += @("--gpt-sovits-dir", $GptSovitsDir) }

Write-Host "[Makima Voice Studio] Launching on http://${BindHost}:${Port} ..." -ForegroundColor Red
& $PythonExe @argsList
