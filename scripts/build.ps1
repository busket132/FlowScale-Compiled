# FlowScale build script (run from the repo root)
#   powershell -ExecutionPolicy Bypass -File scripts\build.ps1 [-Neural]
param(
    [switch]$Neural
)

$ErrorActionPreference = "Stop"

if (-not $env:VCPKG_ROOT) {
    Write-Error "VCPKG_ROOT is not set. See docs/BUILDING.md."
}

$preset = if ($Neural) { "windows-release-neural" } else { "windows-release" }

$buildDir = if ($Neural) { "build-neural" } else { "build" }
$packageName = if ($Neural) { "FlowScale-portable-neural" } else { "FlowScale-portable" }
if ($Neural) {
    powershell -ExecutionPolicy Bypass -File "$PSScriptRoot\fetch-onnxruntime.ps1"
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
Write-Host "== Configure ($preset)" -ForegroundColor Cyan
cmake --preset $preset
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "== Compile D3D12 shaders (including XeOpt)" -ForegroundColor Cyan
powershell -ExecutionPolicy Bypass -File "$PSScriptRoot\compile_d3d12_shaders.ps1" -OutDir "$buildDir\Release\shaders\d3d12"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "== Build" -ForegroundColor Cyan
cmake --build --preset $preset --config Release
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "== Test math and compile runtime shaders" -ForegroundColor Cyan
ctest --test-dir $buildDir -C Release --no-tests=error --output-on-failure
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "== Collect package" -ForegroundColor Cyan
powershell -ExecutionPolicy Bypass -File "$PSScriptRoot\package.ps1" -BuildDir "$buildDir\Release" -Name $packageName
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
Write-Host "Done (run dist\$packageName.zip contents)" -ForegroundColor Green
