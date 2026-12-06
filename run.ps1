# Windows equivalent of the Makefile:  .\run.ps1 [run|quick|setup|test|bench|serve|watch|docker|docker-test]
param([string]$Target = "run")
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$env:PYTHONPATH = Join-Path $PSScriptRoot "src"
$py = if (Test-Path ".venv\Scripts\python.exe") { ".venv\Scripts\python.exe" } else { "python" }

switch ($Target) {
    "run"         { & $py -m voiceaudit demo --out out }
    "quick"       { & $py -m voiceaudit demo --quick --out out-quick }
    "setup"       { python -m venv .venv; & .venv\Scripts\python.exe -m pip install --require-hashes -r requirements-dev.txt }
    "test"        { & $py -m pytest }
    "bench"       { & $py -m voiceaudit bench --n 100000 --n-single 10000 --out out\bench.json }
    "serve"       { & $py -m voiceaudit serve --port 8080 }
    "watch"       { & $py -m voiceaudit watch --inbox inbox --outbox outbox }
    "docker"      { docker build -t voiceaudit .; if ($?) { docker run --rm -v "${PWD}\out:/app/out" voiceaudit } }
    "docker-test" { docker build --target test -t voiceaudit-test . }
    default       { Write-Error "unknown target '$Target'" }
}
exit $LASTEXITCODE
