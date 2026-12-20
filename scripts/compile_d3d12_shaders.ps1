param(
    [string]$ShaderDir = "src\framegen\shaders_d3d12",
    [string]$OutDir    = "build\shaders\d3d12"
)

$ErrorActionPreference = "Stop"

# Locate dxc.exe from Windows SDK or PATH
$dxc = Get-Command dxc.exe -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Source
if (-not $dxc) {
    $kits = Get-ChildItem "C:\Program Files (x86)\Windows Kits\10\bin\*\x64\dxc.exe" -ErrorAction SilentlyContinue |
            Sort-Object FullName -Descending | Select-Object -First 1
    if ($kits) { $dxc = $kits.FullName }
}
if (-not $dxc) {
    throw "dxc.exe not found. Install Windows 10/11 SDK or DirectX Shader Compiler."
}

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
Write-Host "Using DXC: $dxc"

$jobs = @(
    @{ File = "ifrnet_enc.hlsl";           Entry = "CS_EncS1_Conv3x3S2" },
    @{ File = "ifrnet_enc.hlsl";           Entry = "CS_EncS1_DwPw" },
    @{ File = "ifrnet_enc.hlsl";           Entry = "CS_EncConv3x3" },
    @{ File = "ifrnet_enc.hlsl";           Entry = "CS_FastEnc_Conv4x4S4" },
    @{ File = "ifrnet_router.hlsl";        Entry = "CS_FrameRouter" },
    @{ File = "ifrnet_router.hlsl";        Entry = "CS_BlendCondConvWeights" },
    @{ File = "ifrnet_dec.hlsl";           Entry = "CS_BuildInputD32" },
    @{ File = "ifrnet_d32_temp.hlsl";      Entry = "CS_BuildInputD32Temp" },
    @{ File = "ifrnet_dec.hlsl";           Entry = "CS_BuildInputLevel" },
    @{ File = "ifrnet_dec.hlsl";           Entry = "CS_IFRDec_InProj" },
    @{ File = "ifrnet_dec.hlsl";           Entry = "CS_IFRDec_DwMoe" },
    @{ File = "ifrnet_dec.hlsl";           Entry = "CS_IFRDec_Dw2Pw2Res" },
    @{ File = "ifrnet_dec.hlsl";           Entry = "CS_IFRDec_Out" },
    @{ File = "fastnet_v9.hlsl";           Entry = "CS_FastDec16_In" },
    @{ File = "fastnet_v9.hlsl";           Entry = "CS_FastDecLvl_In" },
    @{ File = "fastnet_v9.hlsl";           Entry = "CS_FastDec_DwPwOut" },
    @{ File = "ifrnet_synth.hlsl";         Entry = "CS_PostWarpSynthLite" },
    @{ File = "ifrnet_upsample_warp.hlsl"; Entry = "CS_ConvexUpsampleAndWarp" },
    @{ File = "ifrnet_upsample_warp.hlsl"; Entry = "CS_BilateralUpsampleAndWarp" },
    @{ File = "xe_d4.hlsl"; Entry = "CS_XeD4In" },
    @{ File = "xe_d4.hlsl"; Entry = "CS_XeD4Out" },
    @{ File = "xe_d8.hlsl"; Entry = "CS_XeD8In" },
    @{ File = "xe_d8.hlsl"; Entry = "CS_XeD8Out" },
    @{ File = "xe_synth.hlsl"; Entry = "CS_XeSynth" },
    @{ File = "xe_warp.hlsl"; Entry = "CS_XeWarp" },
    @{ File = "xe_s8.hlsl"; Entry = "CS_XeS8" }
)

foreach ($j in $jobs) {
    $src = Join-Path $ShaderDir $j.File
    $dst = Join-Path $OutDir ($j.Entry + ".cso")
    Write-Host "Compiling $($j.Entry) (cs_6_2, -enable-16bit-types)..."
    & $dxc -T cs_6_2 -E $j.Entry -enable-16bit-types -O3 -WX -I $ShaderDir -Fo $dst $src
    if ($LASTEXITCODE -ne 0) {
        throw "DXC compilation failed for $($j.Entry)"
    }
}

Write-Host "OK: Compiled all $($jobs.Count) FlowIFRNet / FlowIFRNetLite / FlowFastNet D3D12 cs_6_2 shaders into $OutDir"
