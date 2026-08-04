# Builds both benchmarks with equivalent flags and runs them pinned to one
# P-core at High priority. Run from the repo root:  .\bench.ps1
param([switch]$SkipBuild)
$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot

$cargo = "$env:USERPROFILE\.cargo\bin\cargo.exe"
$gpp = Get-ChildItem "$env:LOCALAPPDATA\Microsoft\WinGet\Packages\BrechtSanders*" -Recurse -Filter 'g++.exe' |
    Select-Object -First 1 -ExpandProperty FullName
if (-not $gpp) { $gpp = (Get-Command g++).Source }

$rustExe = Join-Path $root 'rust\target\release\bench.exe'
$cppExe = Join-Path $root 'cpp\bench_cpp.exe'

if (-not $SkipBuild) {
    Write-Host '== building rust (cargo --release, target-cpu=native) =='
    $env:RUSTFLAGS = '-C target-cpu=native'
    & $cargo build --release --manifest-path (Join-Path $root 'rust\Cargo.toml')
    if ($LASTEXITCODE -ne 0) { throw 'rust build failed' }

    Write-Host '== building c++ (g++ -O3 -march=native -std=c++20 -static) =='
    # -Wa,-muse-unaligned-vector-move works around a MinGW GCC bug: 32-byte
    # YMM spills use vmovdqa on a stack GCC only aligns to 16 bytes, which
    # crashes with 0xC0000005. Not needed on Linux.
    & $gpp -O3 -march=native -std=c++20 -DNDEBUG -static '-Wa,-muse-unaligned-vector-move' (Join-Path $root 'cpp\bench.cpp') -o $cppExe -lpsapi
    if ($LASTEXITCODE -ne 0) { throw 'c++ build failed' }
}

"binary size rust: {0:N0} bytes" -f (Get-Item $rustExe).Length
"binary size cpp : {0:N0} bytes" -f (Get-Item $cppExe).Length

function Invoke-Pinned([string]$exe) {
    $out = Join-Path $env:TEMP ([IO.Path]::GetRandomFileName())
    $p = Start-Process -FilePath $exe -NoNewWindow -PassThru -RedirectStandardOutput $out
    # Pin to logical CPU 0 (a P-core on hybrid parts); warmup absorbs the
    # few ms before affinity takes effect.
    try { $p.ProcessorAffinity = 0x1; $p.PriorityClass = 'High' } catch {}
    $p.WaitForExit()
    Get-Content $out
    Remove-Item $out
}

Write-Host "`n== c++ =="
Invoke-Pinned $cppExe
Write-Host "`n== rust =="
Invoke-Pinned $rustExe
