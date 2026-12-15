[CmdletBinding()]
param([string]$Destination = (Join-Path $PSScriptRoot '../_deps/rife-directml'))

$ErrorActionPreference = 'Stop'
$root = [System.IO.Path]::GetFullPath($ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Destination))
$scratch = Join-Path ([System.IO.Path]::GetTempPath()) ([Guid]::NewGuid().ToString())
New-Item -ItemType Directory -Path $scratch | Out-Null
try {
    function Save-Package($id, $version, $name, $sha256) {
        $zip = Join-Path $scratch "$name.zip"
        $uri = "https://api.nuget.org/v3-flatcontainer/$id/$version/$id.$version.nupkg"
        Invoke-WebRequest -UseBasicParsing -Uri $uri -OutFile $zip
        $actual = (Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash
        if ($actual -ne $sha256) { throw "NuGet archive hash mismatch: $id $version" }
        $unpacked = Join-Path $scratch $name
        Expand-Archive -LiteralPath $zip -DestinationPath $unpacked
        return $unpacked
    }
    $ort = Save-Package 'microsoft.ml.onnxruntime.directml' '1.23.0' 'ort' 'a33ec2382b3c440bab74042a135733bb6e5085f293b908d3997688a58fe307e7'
    $dml = Save-Package 'microsoft.ai.directml' '1.15.4' 'dml' '4e7cb7ddce8cf837a7a75dc029209b520ca0101470fcdf275c1f49736a3615b9'
    $headerDir = Join-Path $ort 'build/native/include'
    $ortNative = Join-Path $ort 'runtimes/win-x64/native'
    $dmlDll = Join-Path $dml 'bin/x64-win/DirectML.dll'
    $inc = Join-Path $root 'include'
    $lib = Join-Path $root 'lib'
    New-Item -ItemType Directory -Force -Path $inc,$lib | Out-Null
    Get-ChildItem -LiteralPath $headerDir -Filter '*.h' -File | Copy-Item -Destination $inc -Force
    foreach ($name in @('onnxruntime.lib', 'onnxruntime.dll', 'onnxruntime_providers_shared.dll')) {
        Copy-Item -LiteralPath (Join-Path $ortNative $name) -Destination $lib -Force
    }
    Copy-Item -LiteralPath $dmlDll -Destination $lib -Force
    if (-not (Test-Path -LiteralPath (Join-Path $inc 'onnxruntime_cxx_api.h') -PathType Leaf)) {
        throw 'Missing ONNX Runtime public headers'
    }
    $notices = Join-Path $root 'notices'
    New-Item -ItemType Directory -Force -Path $notices | Out-Null
    Copy-Item -LiteralPath (Join-Path $ort 'LICENSE') -Destination (Join-Path $notices 'ONNX-Runtime-LICENSE.txt') -Force
    Copy-Item -LiteralPath (Join-Path $ort 'ThirdPartyNotices.txt') -Destination (Join-Path $notices 'ONNX-Runtime-ThirdPartyNotices.txt') -Force
    Copy-Item -LiteralPath (Join-Path $dml 'LICENSE.txt') -Destination (Join-Path $notices 'DirectML-LICENSE.txt') -Force
    Copy-Item -LiteralPath (Join-Path $dml 'LICENSE-CODE.txt') -Destination (Join-Path $notices 'DirectML-LICENSE-CODE.txt') -Force
    Copy-Item -LiteralPath (Join-Path $dml 'ThirdPartyNotices.txt') -Destination (Join-Path $notices 'DirectML-ThirdPartyNotices.txt') -Force
    Write-Output $root
}
finally {
    Remove-Item -LiteralPath $scratch -Recurse -Force
}
