[CmdletBinding()]
param(
    [string]$Version = "0.1.0",
    [string]$ScoopBucketPath = "C:\Users\Alexéy Shishkin\Documents\Kingston\Personal Projects\Programming\Projects\scoop-bucket\bucket\diam-audio.json",
    [switch]$SkipBuild
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Push-Location $RepoRoot

function Write-Utf8NoBomNoTrailingNewline {
    param(
        [Parameter(Mandatory = $true)][string]$Path,
        [Parameter(Mandatory = $true)][string]$Content
    )
    $normalized = $Content.TrimEnd("`r", "`n")
    $utf8NoBom = New-Object System.Text.UTF8Encoding($false)
    [System.IO.File]::WriteAllText($Path, $normalized, $utf8NoBom)
}

function Get-PeImportsPurePowerShell {
    param([Parameter(Mandatory = $true)][string]$DllPath)

    $bytes = [System.IO.File]::ReadAllBytes($DllPath)
    if ($bytes.Length -lt 64 -or $bytes[0] -ne 0x4D -or $bytes[1] -ne 0x5A) {
        throw "Invalid PE DOS header in $DllPath"
    }
    $peOffset = [BitConverter]::ToInt32($bytes, 0x3C)
    if ($peOffset -lt 0 -or ($peOffset + 24) -gt $bytes.Length) {
        throw "Invalid PE offset in $DllPath"
    }
    if ([BitConverter]::ToUInt32($bytes, $peOffset) -ne 0x00004550) {
        throw "Missing PE signature in $DllPath"
    }

    $coffOffset = $peOffset + 4
    $numSections = [BitConverter]::ToUInt16($bytes, $coffOffset + 2)
    $optSize = [BitConverter]::ToUInt16($bytes, $coffOffset + 16)
    $optOffset = $coffOffset + 20
    $magic = [BitConverter]::ToUInt16($bytes, $optOffset)

    if ($magic -eq 0x020B) {
        # PE32+
        $dataDirOffset = $optOffset + 112
    } elseif ($magic -eq 0x010B) {
        # PE32
        $dataDirOffset = $optOffset + 96
    } else {
        throw "Unsupported PE optional header magic: 0x{0:X}" -f $magic
    }

    # Import Table is DataDirectory[1]
    $importRva = [BitConverter]::ToUInt32($bytes, $dataDirOffset + 8)
    if ($importRva -eq 0) {
        return @()
    }

    $secTableOffset = $optOffset + $optSize
    $sections = @()
    for ($i = 0; $i -lt $numSections; $i++) {
        $sOff = $secTableOffset + ($i * 40)
        $sections += [PSCustomObject]@{
            VirtualSize = [BitConverter]::ToUInt32($bytes, $sOff + 8)
            VirtualAddr = [BitConverter]::ToUInt32($bytes, $sOff + 12)
            RawSize     = [BitConverter]::ToUInt32($bytes, $sOff + 16)
            RawPtr      = [BitConverter]::ToUInt32($bytes, $sOff + 20)
        }
    }

    function Convert-RvaToOffset {
        param([uint32]$Rva)
        foreach ($sec in $sections) {
            $span = [Math]::Max($sec.VirtualSize, $sec.RawSize)
            if ($Rva -ge $sec.VirtualAddr -and $Rva -lt ($sec.VirtualAddr + $span)) {
                return [int]($sec.RawPtr + ($Rva - $sec.VirtualAddr))
            }
        }
        return -1
    }

    function Read-AsciiZ {
        param([int]$Offset)
        if ($Offset -lt 0 -or $Offset -ge $bytes.Length) {
            return ""
        }
        $end = $Offset
        while ($end -lt $bytes.Length -and $bytes[$end] -ne 0) {
            $end++
        }
        return [System.Text.Encoding]::ASCII.GetString($bytes, $Offset, $end - $Offset)
    }

    $impFileOff = Convert-RvaToOffset $importRva
    if ($impFileOff -lt 0) {
        throw "Failed to map PE import table RVA to file offset"
    }

    $dllNames = New-Object System.Collections.Generic.List[string]
    $cursor = $impFileOff
    while (($cursor + 20) -le $bytes.Length) {
        $origFirstThunk = [BitConverter]::ToUInt32($bytes, $cursor)
        $timeDateStamp = [BitConverter]::ToUInt32($bytes, $cursor + 4)
        $forwarderChain = [BitConverter]::ToUInt32($bytes, $cursor + 8)
        $nameRva = [BitConverter]::ToUInt32($bytes, $cursor + 12)
        $firstThunk = [BitConverter]::ToUInt32($bytes, $cursor + 16)
        if ($origFirstThunk -eq 0 -and $timeDateStamp -eq 0 -and $forwarderChain -eq 0 -and $nameRva -eq 0 -and $firstThunk -eq 0) {
            break
        }
        if ($nameRva -ne 0) {
            $nameOff = Convert-RvaToOffset $nameRva
            $name = Read-AsciiZ $nameOff
            if ($name.Length -gt 0) {
                $dllNames.Add($name)
            }
        }
        $cursor += 20
    }
    return $dllNames.ToArray()
}

function Find-DumpbinExe {
    $cmd = Get-Command dumpbin -ErrorAction SilentlyContinue
    if ($cmd) {
        return $cmd.Source
    }
    $roots = @(
        "${env:ProgramFiles}\Microsoft Visual Studio",
        "${env:ProgramFiles(x86)}\Microsoft Visual Studio"
    )
    foreach ($root in $roots) {
        if (Test-Path $root) {
            $found = Get-ChildItem -Path $root -Filter "dumpbin.exe" -Recurse -ErrorAction SilentlyContinue |
                Where-Object { $_.FullName -match "Hostx64\\x64\\dumpbin\.exe$" } |
                Select-Object -First 1
            if ($found) {
                return $found.FullName
            }
        }
    }
    return $null
}

try {
    if (-not $SkipBuild) {
        Write-Host "==> Building stripped release artifacts (diam-audio.exe & diamaudio.dll)..."
        & cargo build --release --locked -p diam-audio-cli -p diam-audio-ffi
        if ($LASTEXITCODE -ne 0) {
            throw "cargo build --release failed with exit code $LASTEXITCODE"
        }
    }

    $cliExe = Join-Path $RepoRoot "target\release\diam-audio.exe"
    $ffiDll = Join-Path $RepoRoot "target\release\diamaudio.dll"
    $ffiLib = Join-Path $RepoRoot "target\release\diamaudio.dll.lib"
    $header = Join-Path $RepoRoot "include\diamaudio.h"
    $javaBinding = Join-Path $RepoRoot "bindings\java\com\diamtek\audio\DiamAudioFFM.java"
    $kotlinBinding = Join-Path $RepoRoot "bindings\kotlin\com\diamtek\audio\DiamAudio.kt"
    $readme = Join-Path $RepoRoot "README.md"
    $license = Join-Path $RepoRoot "LICENSE"

    foreach ($req in @($cliExe, $ffiDll, $ffiLib, $header, $javaBinding, $kotlinBinding, $readme, $license)) {
        if (-not (Test-Path $req)) {
            throw "Missing expected release artifact: $req"
        }
    }

    $maxBytes = 3670016 # 3.5 MiB strict budget
    $cliSize = (Get-Item $cliExe).Length
    $dllSize = (Get-Item $ffiDll).Length
    Write-Host ("==> Binary sizes: diam-audio.exe = {0:N0} B ({1:N2} MiB), diamaudio.dll = {2:N0} B ({3:N2} MiB)" -f `
        $cliSize, ($cliSize / 1MB), $dllSize, ($dllSize / 1MB))

    if ($cliSize -ge $maxBytes) {
        throw "diam-audio.exe size $cliSize bytes exceeds 3.5 MiB ceiling ($maxBytes)"
    }
    if ($dllSize -ge $maxBytes) {
        throw "diamaudio.dll size $dllSize bytes exceeds 3.5 MiB ceiling ($maxBytes)"
    }

    Write-Host "==> Auditing diamaudio.dll PE import dependencies..."
    $dumpbin = Find-DumpbinExe
    if ($dumpbin) {
        Write-Host "    Using dumpbin: $dumpbin"
        & $dumpbin /dependents $ffiDll
    } else {
        Write-Host "    dumpbin.exe not found; using pure-PowerShell PE import-table parser."
    }

    $imports = Get-PeImportsPurePowerShell -DllPath $ffiDll
    Write-Host "    Imported DLLs: $($imports -join ', ')"
    foreach ($dll in $imports) {
        $lower = $dll.ToLowerInvariant()
        if ($lower -match "vcruntime|msvcp|ucrtbase|api-ms-win-crt|libstdc\+\+|libgcc|msvcrt") {
            throw "Forbidden C/C++ runtime dependency found in diamaudio.dll: $dll"
        }
    }

    $distDir = Join-Path $RepoRoot "dist"
    $stagingDir = Join-Path $distDir "staging-v$Version"
    $zipName = "diam-audio-v$Version-windows-x86_64.zip"
    $zipPath = Join-Path $distDir $zipName

    if (Test-Path $stagingDir) {
        Remove-Item -Path $stagingDir -Recurse -Force
    }
    New-Item -ItemType Directory -Force -Path $stagingDir | Out-Null
    New-Item -ItemType Directory -Force -Path (Join-Path $stagingDir "include") | Out-Null
    New-Item -ItemType Directory -Force -Path (Join-Path $stagingDir "bindings\java") | Out-Null
    New-Item -ItemType Directory -Force -Path (Join-Path $stagingDir "bindings\kotlin") | Out-Null

    Copy-Item $cliExe (Join-Path $stagingDir "diam-audio.exe") -Force
    Copy-Item $ffiDll (Join-Path $stagingDir "diamaudio.dll") -Force
    Copy-Item $ffiLib (Join-Path $stagingDir "diamaudio.dll.lib") -Force
    Copy-Item $header (Join-Path $stagingDir "include\diamaudio.h") -Force
    Copy-Item $javaBinding (Join-Path $stagingDir "bindings\java\DiamAudioFFM.java") -Force
    Copy-Item $kotlinBinding (Join-Path $stagingDir "bindings\kotlin\DiamAudio.kt") -Force
    Copy-Item $readme (Join-Path $stagingDir "README.md") -Force
    Copy-Item $license (Join-Path $stagingDir "LICENSE") -Force

    if (Test-Path $zipPath) {
        Remove-Item $zipPath -Force
    }
    Compress-Archive -Path (Join-Path $stagingDir "*") -DestinationPath $zipPath -CompressionLevel Optimal -Force
    Remove-Item -Path $stagingDir -Recurse -Force

    $sha256 = (Get-FileHash -Algorithm SHA256 -Path $zipPath).Hash.ToLowerInvariant()
    $zipSize = (Get-Item $zipPath).Length
    Write-Host ("==> Created bundle: {0} ({1:N0} B)" -f $zipPath, $zipSize)
    Write-Host "==> SHA256: $sha256"

    $scoopManifest = @"
{
    "version": "$Version",
    "description": "Zero-dependency, memory-safe real-time voice DSP & constant-size Opus engine in pure Rust",
    "homepage": "https://github.com/DiamTek/diam-audio-core",
    "license": "LGPL-3.0",
    "architecture": {
        "64bit": {
            "url": "https://github.com/DiamTek/diam-audio-core/releases/download/v$Version/diam-audio-v$Version-windows-x86_64.zip",
            "hash": "$sha256"
        }
    },
    "bin": "diam-audio.exe",
    "checkver": "github",
    "autoupdate": {
        "architecture": {
            "64bit": {
                "url": "https://github.com/DiamTek/diam-audio-core/releases/download/v`$version/diam-audio-v`$version-windows-x86_64.zip"
            }
        }
    }
}
"@

    $repoScoopPath = Join-Path $RepoRoot "scoop\diam-audio.json"
    Write-Utf8NoBomNoTrailingNewline -Path $repoScoopPath -Content $scoopManifest
    Write-Host "==> Updated $repoScoopPath"

    $scoopDir = Split-Path -Parent $ScoopBucketPath
    if (Test-Path $scoopDir) {
        Write-Utf8NoBomNoTrailingNewline -Path $ScoopBucketPath -Content $scoopManifest
        Write-Host "==> Synced Scoop manifest to $ScoopBucketPath"
    } else {
        Write-Warning "Local scoop-bucket directory not found at $scoopDir; skipped syncing external manifest."
    }

    $scoopRepoRoot = Split-Path -Parent $scoopDir
    Write-Host ""
    Write-Host "=== Manual Git Publish Commands (review before executing) ==="
    Write-Host "# 1. DiamTek/diam-audio-core:"
    Write-Host "cd `"$RepoRoot`""
    Write-Host "git add scoop/diam-audio.json"
    Write-Host "git commit -m `"chore(release): prepare v$Version release manifest and packaging`""
    Write-Host "git push origin main"
    Write-Host "gh release create v$Version `"dist/$zipName`" --title `"v$Version`" --notes `"DiamTek Audio Core v$Version`""
    Write-Host ""
    Write-Host "# 2. DiamTek/scoop-bucket:"
    Write-Host "cd `"$scoopRepoRoot`""
    Write-Host "git add bucket/diam-audio.json"
    Write-Host "git commit -m `"diam-audio: add version $Version`""
    Write-Host "git push origin main"
} finally {
    Pop-Location
}