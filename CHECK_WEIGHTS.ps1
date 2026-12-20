param([string]$ExeDir = ".")
$ErrorActionPreference = 'Stop'
if (!(Test-Path -LiteralPath (Join-Path $ExeDir 'FlowScale.exe'))) { throw 'Pass -ExeDir path to the folder containing FlowScale.exe' }
$path = Join-Path $ExeDir 'neural_hlsl_weights.bin'
if (!(Test-Path -LiteralPath $path)) { $path = Join-Path $ExeDir 'models/neural_hlsl_weights.bin' }
$hash = (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash
Write-Host $path $hash
if ($hash -ne '09fe5ea5de15afac6ba5d8f32c5357e7605b10b0393736179845bbc0f7d9a325') { throw 'Weights differ from uploaded best.pt' }
Write-Host 'MATCH FlowFastNet v4.5.4 / FSNW v10. Restart the app and confirm Neural HLSL ready in its log.'
