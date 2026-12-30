# The programs to give away, made from the current commit: one for processors with AVX2 (almost all since 2013), compiled a second time with the profile
# of a minute of its own games, and one for any 64-bit processor. Both must pass the tests, search the same nodes and survive the fuzzing.
# -Played: the program that won the matches; the two must search the same nodes as it did.
# Publishes nothing. Needs `rustup component add llvm-tools`, and a Python that has python-chess for the fuzzing.
#   .\tools\release.ps1 [-Out dist] [-Features syzygy] [-Threads 14] [-Python python] [-Played rictus.exe]
param([string]$Out = 'dist', [string]$Features = '', [int]$Threads = 0, [string]$Python = 'python', [int]$FuzzSeconds = 120, [string]$Played = '')
$ErrorActionPreference = 'Stop'
Set-Location (Join-Path $PSScriptRoot '..')
if (git status --porcelain --untracked-files=no) { throw 'uncommitted changes: the programs must match a commit' }
if (-not $Threads) { $Threads = [Environment]::ProcessorCount }
$version = [regex]::Match((Get-Content -Raw 'Cargo.toml'), 'version = "([^"]+)"').Groups[1].Value
$profdata = Get-ChildItem "$(rustc --print sysroot)\lib\rustlib\*\bin\llvm-profdata.exe" | Select-Object -First 1 -ExpandProperty FullName
if (-not $profdata) { throw 'llvm-profdata is missing: rustup component add llvm-tools' }
$work = (New-Item -ItemType Directory -Force 'target_release').FullName
$log = "$work\release.log"; Set-Content $log ''
# cargo reports on the error stream, which Windows PowerShell would take for a failure
function Invoke-Cargo($what, $flags, $dir) {
    # crt-static: the program starts on a Windows that has no Visual C++ libraries. remap: the compiler writes the paths of the libraries into the program,
    # and they hold the name of whoever compiles
    $env:RUSTFLAGS = "-C target-feature=+crt-static --remap-path-prefix=$env:USERPROFILE=home $flags"
    cmd /c "cargo $what --release --offline $(if ($Features) { "--features $Features" }) --target-dir `"$work\$dir`" >> `"$log`" 2>&1"
    $env:RUSTFLAGS = $null
    if ($LASTEXITCODE) { throw "cargo $what failed, see $log" }
    "$work\$dir\release\rictus.exe"
}
$env:RUST_TEST_THREADS = 1  # with RICTUS_TB set, the tests that open the endgame tables, shared by the whole program, would disturb the games of the others
$null = Invoke-Cargo 'test' '' 'plain'
$plain = Invoke-Cargo 'build' '' 'plain'
Remove-Item -Recurse -Force "$work\raw", "$work\games" -ErrorAction SilentlyContinue
$null = New-Item -ItemType Directory "$work\games"
$gen = Invoke-Cargo 'build' "-C target-cpu=x86-64-v3 -Cprofile-generate=$work\raw" 'gen'
& $gen datagen 999999999 $Threads "$work\games\p" 5000 1 4 --minutes 1 | Select-Object -Last 1
& $profdata merge -o "$work\merged.profdata" "$work\raw"
if ($LASTEXITCODE) { throw 'llvm-profdata failed' }
$fast = Invoke-Cargo 'build' "-C target-cpu=x86-64-v3 -Cprofile-use=$work\merged.profdata" 'fast'

$nodes = @($plain, $fast, $Played | Where-Object { $_ } | ForEach-Object { (& $_ bench 13)[0] })
if (@($nodes | Select-Object -Unique).Count -ne 1) { throw "the programs search differently: $nodes" }
if (Select-String -Path $plain, $fast -Pattern 'VCRUNTIME' -Quiet) { throw 'a program needs the Visual C++ libraries' }
if (Select-String -Path $plain, $fast -Pattern '[A-Za-z]:[\\/]Users[\\/]' -Quiet) { throw 'a program holds a path with the name of a user' }
New-Item -ItemType Directory -Force $Out | Out-Null
foreach ($p in @(@($plain, 'x86-64'), @($fast, 'x86-64-avx2'))) {
    & $Python tools\fuzz.py $p[0] $FuzzSeconds (Get-Random -Maximum 1000000) | Select-Object -Last 1 | Tee-Object -Variable said
    if ($said -notmatch ' 0 failed') { throw "fuzzing failed on $($p[0])" }
    Copy-Item $p[0] "$Out\rictus-$version-windows-$($p[1]).exe" -Force
}
Copy-Item LICENSE, LICENSE-THIRD-PARTY.txt $Out -Force
"Rictus $version, commit $(git rev-parse --short HEAD), bench 13 = $($nodes[0]): $((Resolve-Path $Out).Path)"
