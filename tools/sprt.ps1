# SPRT test of a new engine build against a base build with fastchess.
# Usage: .\tools\sprt.ps1 -New path\new.exe -Base path\base.exe [-Tc 8+0.08] [-Elo1 3] [-Concurrency 14]
param(
    [Parameter(Mandatory)][string]$New,
    [Parameter(Mandatory)][string]$Base,
    [string]$Tc = '8+0.08',
    [double]$Elo0 = 0,
    [double]$Elo1 = 3,
    [int]$Concurrency = 14,
    [int]$Rounds = 100000,
    [int]$Hash = 16,
    [string]$Name = (Get-Date -Format 'yyyyMMdd-HHmmss'),
    # UCI options for the new engine only, e.g. -NewOption 'option.UseNNUE=true'
    [string[]]$NewOption = @(),
    # resign only when BOTH engines report the score (fastchess `twosided=true`): use it when the two builds have different evaluation scales (net vs net),
    # because one-sided resignation lets a build with exaggerated scores lose games it would have drawn. Off by default so older results stay comparable.
    [switch]$TwoSidedResign,
    # play every game out (no resign adjudication): needed when the test is about converting large advantages
    [switch]$NoResign
)
# External tools live outside the repo: $env:RICTUS_TOOLS, or a `chess-tools` folder next to the repo folder.
$tools = if ($env:RICTUS_TOOLS) { $env:RICTUS_TOOLS } else { Join-Path $PSScriptRoot '..\..\chess-tools' }
$fc = Join-Path $tools 'fastchess\fastchess-windows-x86-64\fastchess.exe'
$book = Join-Path $tools 'books\UHO_4060_v4.epd'
$out = Join-Path $PSScriptRoot "..\runs\$Name"
New-Item -ItemType Directory -Force $out | Out-Null
$resignArgs = @('-resign', 'movecount=3', 'score=600')
if ($TwoSidedResign) { $resignArgs += 'twosided=true' }
if ($NoResign) { $resignArgs = @() }

& $fc `
    -engine cmd=$New name=new @NewOption `
    -engine cmd=$Base name=base `
    -each tc=$Tc option.Hash=$Hash `
    -openings file=$book format=epd order=random `
    -games 2 -rounds $Rounds -repeat -concurrency $Concurrency `
    -sprt elo0=$Elo0 elo1=$Elo1 alpha=0.05 beta=0.05 model=normalized `
    -draw movenumber=40 movecount=8 score=10 `
    @resignArgs `
    -recover -ratinginterval 50 `
    -pgnout file="$out\games.pgn" 2>&1 | Tee-Object "$out\log.txt"
