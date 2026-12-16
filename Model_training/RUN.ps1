$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$py = ".\.venv\Scripts\python.exe"
if (-not (Test-Path $py)) { $py = "python" }

$steps = @(
    @("download_videos.py", "--out", ".\videos"),
    @("extract_triplets.py", "--input", ".\videos", "--out", ".\dataset_triplets", "--resize-w", "640", "--resize-h", "360", "--size", "0", "--stride", "12", "--gaps", "1,2", "--max-cut", "0.10", "--max-per-video", "2000", "--max-triplets", "16000"),
    @("train_triplets.py", "--data", ".\dataset_triplets", "--arch", "synth", "--scales", "6", "--epochs", "60", "--bs", "16", "--lr", "0", "--base-ch", "16", "--b2-mid", "16", "--crop", "0", "--cache-ssd", "--workers", "2"),
    @("export_hlsl_weights.py", "--ckpt", "runs\flowmask\best.pt", "--out", "neural_hlsl_weights.bin")
)

Start-Transcript -Path ".\run_all.log" -Append
try {
    foreach ($argsList in $steps) {
        Write-Host "`n=== [$(Get-Date -Format 'HH:mm:ss')] Запуск: $py $($argsList -join ' ') ===" -ForegroundColor Cyan
        & $py @argsList
        if ($LASTEXITCODE -ne 0) {
            throw "Шаг упал с кодом ${LASTEXITCODE}: $($argsList[0])"
        }
    }
    Write-Host "`n=== Готово! Веса FSNW v5 (FlowCorrSynth, 6 scales) сохранены в neural_hlsl_weights.bin ===" -ForegroundColor Green
}
finally {
    Stop-Transcript
}
