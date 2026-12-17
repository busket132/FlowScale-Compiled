$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    $py = '.\.venv\Scripts\python.exe'
    if (!(Test-Path -LiteralPath $py)) { $py = 'python' }
    & $py -u overnight.py @args
    $code = $LASTEXITCODE
} finally {
    Pop-Location
}
exit $code
