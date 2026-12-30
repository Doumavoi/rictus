# Strength anchor: plays an engine against Stockfish limited with UCI_Elo, one match per level.
# Usage: .\tools\anchor.ps1 -Engine path\rictus.exe -Name v070 [-Levels 2900,3100,3190] [-Games 200] [-Tc 10+0.1]
# The result is a point on Stockfish's own UCI_Elo scale (not CCRL-comparable); use it to compare versions under the same conditions.
param(
    [Parameter(Mandatory)][string]$Engine,
    [Parameter(Mandatory)][string]$Name,
    [int[]]$Levels = @(2900, 3100, 3190),
    [int]$Games = 200,
    [string]$Tc = '10+0.1',
    [int]$Concurrency = 14,
    [int]$Hash = 16
)
$tools = if ($env:RICTUS_TOOLS) { $env:RICTUS_TOOLS } else { Join-Path $PSScriptRoot '..\..\chess-tools' }
$fc = Join-Path $tools 'fastchess\fastchess-windows-x86-64\fastchess.exe'
$sf = Join-Path $tools 'stockfish\stockfish\stockfish-windows-x86-64-universal.exe'
$book = Join-Path $tools 'books\UHO_4060_v4.epd'
$out = Join-Path $PSScriptRoot "..\runs\anchor-$Name"
New-Item -ItemType Directory -Force $out | Out-Null
foreach ($lvl in $Levels) {
    & $fc `
        -engine cmd=$Engine name=rictus `
        -engine cmd=$sf name=sf option.UCI_LimitStrength=true option.UCI_Elo=$lvl `
        -each tc=$Tc option.Hash=$Hash `
        -openings file=$book format=epd order=random `
        -games 2 -rounds ($Games / 2) -repeat -concurrency $Concurrency `
        -draw movenumber=40 movecount=8 score=10 `
        -resign movecount=3 score=600 `
        -recover -ratinginterval 50 `
        -pgnout file="$out\sf$lvl.pgn" 2>&1 | Out-File -Encoding utf8 "$out\sf$lvl.log"
}
