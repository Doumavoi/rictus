# External level: Rictus against engines of known strength, with 1 thread then with 4.
# Usage: .\tools\gauntlet.ps1 -Engine target\release\rictus.exe [-List ..\chess-tools\engines\gauntlet.csv] [-Games 400] [-Tc 10+0.1] [-Threads 1,4]
# The list holds one opponent per line: `name;path of the exe;rating with 1 thread;rating with 4 threads` (from one rating list, CCRL Blitz for example;
# leave a rating empty to skip that match). Choose three or four opponents within about 150 points of the expected level, by different authors.
# The machine must do nothing else: these are games on the clock. The openings are always the same, so that two versions can be compared.
param(
    [Parameter(Mandatory)][string]$Engine,
    [string]$List,
    [int]$Games = 400,
    [string]$Tc = '10+0.1',
    [string[]]$Threads = @(1, 4),   # text: with `powershell -File`, 1,4 would be read as the number 14
    [int]$HashPerThread = 32,
    # Short games from unbalanced openings stretch the differences between engines: 1.6 times (1.4 to 1.8) on 800 games against four rated engines, 2026-12-23.
    # Without this, the level comes out too high against weak opponents and too low against strong ones.
    [double]$Stretch = 1.6,
    [int]$Cores = 0,
    [string]$Name = (Get-Date -Format 'yyyyMMdd-HHmm')
)
$ErrorActionPreference = 'Stop'
$tools = if ($env:RICTUS_TOOLS) { $env:RICTUS_TOOLS } else { Join-Path $PSScriptRoot '..\..\chess-tools' }
if (-not $List) { $List = Join-Path $tools 'engines\gauntlet.csv' }
if (-not $Cores) { $Cores = (Get-CimInstance Win32_Processor | Measure-Object NumberOfCores -Sum).Sum }
$fc = (Resolve-Path (Join-Path $tools 'fastchess\fastchess-windows-x86-64\fastchess.exe')).Path
$book = (Resolve-Path (Join-Path $tools 'books\UHO_4060_v4.epd')).Path
$me = (Resolve-Path $Engine).Path
$out = Join-Path $PSScriptRoot "..\runs\gauntlet-$Name"
New-Item -ItemType Directory -Force $out | Out-Null
$foes = @(Get-Content $List | Where-Object { $_.Trim() -and -not $_.StartsWith('#') } | ForEach-Object {
        $f = $_.Split(';') | ForEach-Object { $_.Trim() }
        if ($f.Count -lt 4) { throw "bad line in ${List}: $_" }
        if (-not (Test-Path $f[1])) { throw "engine not found: $($f[1])" }
        [pscustomobject]@{ Name = $f[0]; Exe = (Resolve-Path $f[1]).Path; Rating = @{ 1 = $f[2]; 4 = $f[3] } }
    })
foreach ($t in [int[]]($Threads -split ',')) {
    $sum = 0.0; $weight = 0.0
    foreach ($foe in $foes) {
        if (-not $foe.Rating[$t]) { continue }
        $log = "$out\$($foe.Name)-$($t)t.log"
        $hash = $HashPerThread * $t
        # fastchess reports on the error stream too, which Windows PowerShell would take for a failure
        $ErrorActionPreference = 'Continue'
        & $fc -engine "cmd=$me" name=Rictus -engine "cmd=$($foe.Exe)" "name=$($foe.Name)" `
            -each "tc=$Tc" "option.Hash=$hash" "option.Threads=$t" `
            -openings "file=$book" format=epd order=random -srand 1 -games 2 -rounds ([math]::Ceiling($Games / 2)) -repeat `
            -concurrency ([math]::Max(1, [math]::Floor($Cores / $t))) -recover -ratinginterval 0 -pgnout "file=$out\$($foe.Name)-$($t)t.pgn" 2>&1 | Out-File -Encoding utf8 $log
        $ErrorActionPreference = 'Stop'
        $line = Select-String -Path $log -Pattern 'Games: (\d+), Wins: (\d+), Losses: (\d+), Draws: (\d+)' | Select-Object -Last 1
        if (-not $line) { Write-Host "$($foe.Name): no result, see $log"; continue }
        $n, $w, $l, $d = $line.Matches[0].Groups[1..4] | ForEach-Object { [double]$_.Value }
        $s = [math]::Min([math]::Max(($w + $d / 2) / $n, 0.5 / $n), 1 - 0.5 / $n)
        $slope = 400 / [math]::Log(10) / ($s * (1 - $s))
        $diff = 400 * [math]::Log10($s / (1 - $s))
        $err = 1.96 * $slope * [math]::Sqrt([math]::Max($w * (1 - $s) * (1 - $s) + $l * $s * $s + $d * (0.5 - $s) * (0.5 - $s), 1) / $n / $n)
        $level = [double]$foe.Rating[$t] + $diff / $Stretch
        $lost = @(Select-String -Path $log -Pattern 'loses on time|disconnect|stall|illegal').Count
        '{0} thread(s) against {1} ({2}): {3} games +{4} ={5} -{6}, {7:+0;-0} +/- {8:0} -> level {9:0}{10}' -f $t, $foe.Name, $foe.Rating[$t], $n, $w, $d, $l, $diff, $err, $level, $(if ($lost) { " ($lost games ended by a fault, see the log)" }) | Tee-Object -Append "$out\summary.txt"
        $err /= $Stretch
        $sum += $level / ($err * $err); $weight += 1 / ($err * $err)
    }
    if (-not $weight) { throw "nothing played with $t thread(s): no opponent of the list has a rating for it" }
    '{0} thread(s): level {1:0} +/- {2:0} on the scale of the list (statistical error only)' -f $t, ($sum / $weight), (1 / [math]::Sqrt($weight)) | Tee-Object -Append "$out\summary.txt"
}
