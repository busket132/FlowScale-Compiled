# Build a portable distribution from one configuration, e.g. build\Release.
param(
    [Parameter(Mandatory = $true)][string]$BuildDir,
    [Parameter(Mandatory = $true)][ValidatePattern('^[a-zA-Z0-9][a-zA-Z0-9._+-]*$')][string]$Name,
    [string]$OutDir = "dist"
)
$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
$exe = Join-Path $BuildDir "FlowScale.exe"
$shaderSource = Join-Path $repo "src\framegen\shaders"
$shaderBuild = Join-Path $BuildDir "shaders\framegen"
$shaders = @(Get-ChildItem -LiteralPath $shaderSource -File -Filter "*.hlsl")
$frameGen = Get-Content -Raw -LiteralPath (Join-Path $repo "src\framegen\FrameGen.cpp")
$required = [regex]::Matches($frameGen, '[a-zA-Z0-9_]+[.]hlsl')
if (!$required.Count) { throw "No runtime shader references found" }
foreach ($shader in $required) {
    if ($shaders.Name -notcontains $shader.Value) { throw "Missing source shader: $($shader.Value)" }
}
if (!(Test-Path -LiteralPath $exe -PathType Leaf)) { throw "Missing $exe" }
foreach ($shader in $shaders) {
    $compiledPath = Join-Path $shaderBuild $shader.Name
    if (!(Test-Path -LiteralPath $compiledPath -PathType Leaf) -or
        (Get-FileHash -LiteralPath $compiledPath).Hash -ne (Get-FileHash -LiteralPath $shader.FullName).Hash) {
        throw "Missing or stale shader: $compiledPath. Rebuild before packaging."
    }
}
foreach ($entry in 'CS_GuardTest','CS_GuardTestR16') {
    $file = Join-Path $BuildDir "shaders/d3d12/$entry.cso"
    if (!(Test-Path -LiteralPath $file -PathType Leaf)) { throw "Missing $file" }
}
# Fail fast if a local incremental build omitted the optional XeOpt binaries.
foreach ($kernel in 'D4In','D4Out','D8In','D8Out','Synth','Warp','S8','D16Build','D16Proj','D16Out','D32Build','D32Proj','D32Out','CoarseDW','S16','S32','Pack16','MidWarp','MidEarly','R16FullWarp','R16FullEarly','R16MidWarp','R16MidEarly') {
    $file = Join-Path $BuildDir "shaders/d3d12/CS_Xe$kernel.cso"
    if (!(Test-Path -LiteralPath $file -PathType Leaf)) { throw "Missing $file. Run scripts/compile_d3d12_shaders.ps1 first." }
}
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$work = Join-Path $OutDir ([guid]::NewGuid().ToString("N"))
$stage = Join-Path $work "app"
$archive = Join-Path $work "package.zip"
$zip = Join-Path $OutDir "$Name.zip"
try {
    $target = Join-Path $stage "shaders\framegen"
    New-Item -ItemType Directory -Path $target -Force | Out-Null
    Copy-Item -LiteralPath $exe -Destination $stage
    $shaders | ForEach-Object { Copy-Item -LiteralPath (Join-Path $shaderBuild $_.Name) -Destination $target }
    Get-ChildItem -LiteralPath $shaderBuild -File -Filter "*.fscso" | Copy-Item -Destination $target
    Get-ChildItem -LiteralPath $BuildDir -Filter "*.dll" -File | Copy-Item -Destination $stage
    $d3d12Build = Join-Path $BuildDir "shaders\d3d12"
    if (Test-Path -LiteralPath $d3d12Build) {
        $d3d12Stage = New-Item -ItemType Directory -Path (Join-Path $stage "shaders\d3d12") -Force
        Get-ChildItem -LiteralPath $d3d12Build -File -Filter "*.cso" | Copy-Item -Destination $d3d12Stage.FullName
    }
    $models = Join-Path $BuildDir "models"
    if (Test-Path -LiteralPath $models) { Copy-Item -LiteralPath $models -Destination $stage -Recurse }
    foreach ($file in "LICENSE", "THIRD_PARTY_NOTICES.md", "README.md") {
        Copy-Item -LiteralPath (Join-Path $repo $file) -Destination $stage
    }
    Copy-Item -LiteralPath (Join-Path $repo "tools\GPU_Scheduling_AB.py") -Destination $stage
    $docs = New-Item -ItemType Directory -Path (Join-Path $stage "docs")
    foreach ($file in "BUILDING.md", "FRAME_DIAGNOSTICS.md", "NEURAL_ENGINE.md", "XEOPT_RU.md") {
        Copy-Item -LiteralPath (Join-Path $repo "docs\$file") -Destination $docs.FullName
    }
    Compress-Archive -Path "$stage\*" -DestinationPath $archive
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $reader = [System.IO.Compression.ZipFile]::OpenRead($archive)
    try {
        $names = @($reader.Entries | Where-Object { $_.Length -gt 0 } | ForEach-Object { $_.FullName.Replace('\','/') })
        foreach ($file in (Get-ChildItem -LiteralPath $stage -Recurse -File)) {
            $relative = $file.FullName.Substring((Get-Item $stage).FullName.Length + 1).Replace('\','/')
            if ($file.Length -gt 0 -and $names -notcontains $relative) { throw "Missing archive entry: $relative" }
        }
    } finally { $reader.Dispose() }
    if (Test-Path -LiteralPath $zip) {
        [System.IO.File]::Replace((Get-Item $archive).FullName, (Get-Item $zip).FullName, (Join-Path (Get-Item $work).FullName "previous.zip"))
    } else {
        Move-Item -LiteralPath $archive -Destination $zip
    }
} finally {
    if (Test-Path -LiteralPath $work) { Remove-Item -LiteralPath $work -Recurse -Force }
}
Write-Host "Packaged -> $zip" -ForegroundColor Green
