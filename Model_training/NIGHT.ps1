param([string]$Videos = ".\videos", [int]$Epochs = 25, [int]$BS = 4, [int]$Count = 7000)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$py = 'python'
if (Test-Path '.venv\Scripts\python.exe') { $py = '.\.venv\Scripts\python.exe' }
function Run-Python { & $py @args; if ($LASTEXITCODE -ne 0) { throw "Python failed: $LASTEXITCODE" } }
$data = '.\dataset_night_864p'; $out = '.\runs\night_scratch'
if (!(Test-Path $Videos)) { throw "Put videos in Model_training\videos" }
if (!(Test-Path "$data\_extracted.ok")) {
 if (Test-Path $data) { throw "Incomplete dataset: rename or remove $data before retry" }
 Run-Python extract_triplets.py --input $Videos --out $data --resize-w 1536 --resize-h 864 --size 0 --stride 12 --gaps 1,2,3 --max-cut 0.18 --max-per-video 1000 --max-triplets $Count --cache-only
 New-Item -ItemType File "$data\_extracted.ok" | Out-Null
}
$extra = @(); if (Test-Path "$out\last.pt") { $extra = @('--init-ckpt', "$out\last.pt") }
Run-Python train_triplets.py --data $data --out $out --arch synth --scales 6 --base-ch 16 --b2-mid 8 --epochs $Epochs --bs $BS --lr 3e-4 --crop 0 --cache-ssd --workers 0 @extra
Run-Python export_hlsl_weights.py --ckpt "$out\best.pt" --out "$out\neural_hlsl_weights.bin"
