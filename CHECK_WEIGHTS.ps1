param([string]$ExeDir = ".")
$ErrorActionPreference = 'Stop'
if (!(Test-Path -LiteralPath (Join-Path $ExeDir 'FlowScale.exe'))) { throw 'Pass -ExeDir path to the folder containing FlowScale.exe' }
$path = Join-Path $ExeDir 'neural_hlsl_weights.bin'
if (!(Test-Path -LiteralPath $path)) { $path = Join-Path $ExeDir 'models/neural_hlsl_weights.bin' }
$hash = (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash
Write-Host $path $hash
if ($hash -ne 'd0c722d9a4475d98c457bd5de183213e55f3d874fb6289b9617f6fe250160447') { throw 'Weights differ from uploaded best.pt' }
Write-Host 'MATCH v7 / FSNW v6. Restart the app and confirm Neural HLSL ready in its log.'
