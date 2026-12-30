# Strength

**About 3540 with one thread on the scale of the [CCRL 40/15 list](https://www.computerchess.org.uk/ccrl/4040/), +/- 30 at least.** This is an estimate, not a rating.

## Against other engines

| Opponent (its rating with one thread, list of 2026-12-29) | Rictus 0.8.3 | Rictus 0.9.0 | **Rictus 1.0.0** |
|---|---|---|---|
| Carp 2.0.0 (3129) | +80 =15 -5 | +86 =14 -0 | +193 =7 -0 |
| Weiss 2.0 (3263) | +58 =27 -15 | +79 =18 -3 | +170 =28 -2 |
| Stormphrax 2.0.0 (3394) | +16 =38 -46 | +50 =43 -7 | +136 =62 -2 |
| Koivisto 8.0 (3487) | +4 =39 -57 | +20 =48 -32 | +79 =107 -14 |
| Koivisto 9.0 (3521) | | | +121 =207 -72 |
| Motor 0.9.0 (3570) | | | +59 =193 -148 |

One thread, 10+0.1, 32 MB of hash, the same openings for all (`tools/gauntlet.ps1`). 0.8.3 and 0.9.0 played 100 games against each on 2026-12-23. 1.0.0 played 200 against each of the first four and 400 against each
of the last two on 2026-12-30, with a program made from the same source and by the same script as the one released.

These conditions stretch the differences between engines about 1.6 times. Once that is taken out, 0.8.3 comes near 3345, 0.9.0 near 3475 and 1.0.0 near 3540. The number of games alone leaves +/- 20 (10 for 1.0.0), what the
method leaves out at least 30. The two strongest opponents, one below 1.0.0 and one above, give 3535 whatever the stretch; the four weaker ones 3560.

With 4 threads on both sides (200 games each, 128 MB): +165 =35 -0 against Weiss 2.0 (3380 with 4 threads) and +73 =110 -17 against Koivisto 8.0 (3550), so about 3600. The computation says 3620, but these two are weaker than
Rictus, and the weaker opponents gave 20 too many with one thread.

## What each change brought

Games of Rictus against itself. Versions before 1.0.0 were never published.

Until 0.8.3 every strength change had to pass a sequential probability ratio test (SPRT) against the previous build. Since 0.9.0 ideas are screened in the
lab ([`docs/lab.md`](lab.md)), and the ones that remain are tested together on the real clock.
Measurements at 8+0.08 with one thread and a 16 MB hash on a fixed opening set unless a line says otherwise, from 2026-12-19 on.
The gains do not add up, and they are smaller against other engines.

| Change | Result |
|---|---|
| NNUE net g0 against the hand-written evaluation | +587 Elo (+/- 92), 304 games |
| NNUE net g1a against net g0, same architecture, better self-play data | +168 Elo (+/- 27), 446 games |
| NNUE net g1b (training data without long drawn-game streaks of lopsided scores) against g1a | +23 Elo (+/- 10), 2400 games |
| NNUE net g1b8 (same data, 8 output buckets chosen by piece count) against g1b | +18 Elo (+/- 10), 2400 games |
| Transposition table in four-slot buckets, against one entry per slot (0.7.2) | +18 Elo (+/- 9), 2400 games |
| Transposition table probe and store in the quiescence search (0.7.4) | +10 Elo (+/- 9), 2400 games |
| Internal iterative reduction (0.7.4) | +14 Elo (+/- 9), 2400 games |
| Improving flag with late move pruning (0.7.4) | +26 Elo (+/- 9), 2400 games |
| Time management: soft budget clock/20 + increment/2 as a stop rule, hard cap three times that (0.7.4) | +33 Elo (+/- 12) at 8+0.08, 1260 games; +28 Elo (+/- 14) at 10+0 with a 250 ms reserve, 1000 games |
| NNUE net g2 (768 -> 512, trained on 346 M positions of self-play: the old set plus 2.5 M games of the 0.7.4 engine, 2026-12-21) against 0.7.4 with net g1b8 | +174 Elo (+/- 18), 722 games |
| The same data, other shapes (separate tests against 0.7.4, same conditions): 768 -> 128 with 1, 2 and 4 king buckets; 768 -> 256 plain and with 4 king buckets; 768 -> 768 | +98 (+/- 15), +137 (+/- 17), +116 (+/- 17); +162 (+/- 17), +146 (+/- 18); +130 (+/- 17, slower search) Elo |
| g2 (768 -> 512) against the 768 x 4 king buckets -> 256 net | +14 Elo (+/- 9), 2400 games |
| Singular extensions on the g2 net (0.8.0) | +23 Elo (+/- 8), 2400 games |
| **Rictus 0.8.0 (net g2 + singular extensions) against 0.7.4 (net g1b8)** | **+184 Elo (+/- 19), 698 games** |
| Label mix of the net's training (weight of the game result against the search score, same data and shape): 0.9, 0.5 and 0.25 against 0.75 (the 0.8.0 net) | -29 (+/- 24), +20 (+/- 8), +29 (+/- 9) Elo; 0.1 and 0.0 against 0.25: -19 (+/- 15), -54 (+/- 21); 0.5 against 0.25: a tie |
| Net trained with result weight 0.5 (0.8.1) against the 0.8.0 net | +20 Elo (+/- 8), 2400 games |
| Static exchange pruning of losing moves in the main search (0.8.1) | +11 Elo (+/- 8), 2400 games |
| History tables kept between the moves of a game (0.8.1) | +11 Elo (+/- 8), 2400 games |
| **Rictus 0.8.1 candidate (result-weight 0.5 net + both search changes) against the result-weight 0.5 net alone** | **+11 Elo (+/- 8), 2400 games** (the two gains overlap) |
| Divisor 30 instead of 20 for the time budget when there is no increment (0.8.2), at 10+0 | +15 Elo (+/- 8), 2400 games |
| Early stop only on a mate given; repetition before the root needs a third occurrence (0.8.2, non-regression test) | -2 (+/- 7) Elo |
| Mate distance pruning (0.8.3, non-regression test) | -1 (+/- 7) Elo |
| Net g3a: the same shape and settings with 210 M more positions from games played by 0.8.1 (0.8.3) | +39 Elo (+/- 9), 2042 games |
| Search of 0.9.0, first set: correction of the evaluation, histories by threats, by the last two moves and by the change of evaluation, the table's score as evaluation, pruning by the reduced depth, and other small changes ([`docs/lab.md`](lab.md)) | +78 Elo (+/- 15), 600 games |
| Search of 0.9.0, second set, against the first | +32 Elo (+/- 13), 800 games |
| Clock that looks at the best move's share of the nodes, at its stability and at a falling score (0.9.0) | +31 Elo (+/- 13), 800 games |
| Net g3b (0.9.0): the data and shape of g3a, trained three times longer | +28 Elo (+/- 5), 8000 games at 20,000 nodes per move |
| Three more ideas: the table's score as evaluation in quiescence; fail high from a slightly shallower table score far above beta; a coming repetition seen one move ahead (0.9.0) | +9 (+/- 5), +6 (+/- 3), +4 (+/- 3) Elo in the lab, 8,000 to 26,000 games on a clock that counts nodes ([`docs/lab.md`](lab.md)) |
| Automatic tuning of 37 settings of the search (SPSA, 32,000 pairs of games in the lab, 0.9.0) | +52 Elo (+/- 5) in the lab, 6,000 other games; +45 (+/- 8) with eight times more nodes, 2,000 games ([`docs/lab.md`](lab.md)) |
| **Rictus 0.9.0 against 0.8.3** | +203 Elo (+/- 25) at 8+0.08 and +256 (+/- 29) at 10+0, 300 games each; +223 (+/- 24) at 40 moves in 10 s, 300 games; +208 (+/- 50) at 40 moves in 60 s, 84 games; +223 (+/- 39) with 4 threads, 60 games; no game lost on time |
| Net of 1.0.0, against g3b at equal nodes: inputs by four king zones and 1024 neurons instead of 512, on 1.5 billion positions; then two longer trainings, the last on 2.1 billion | +105 (+/- 3), then +18 (+/- 2) and +10 (+/- 2) Elo, 48,000 games each at 10,000 nodes per move. A node takes about a third longer |
| The three corrections of the evaluation learn together (1.0.0) | +27 Elo (+/- 9) at 4.5 million nodes per move |
| Faster search (3 to 24 % depending on the machine and the size of the table), and hash table entries of 8 bytes instead of 16 (1.0.0) | +22 Elo (+/- 10) at 2+0.02 with a 1 MB table, 1500 games |
| Twenty-four ideas for the search, out of eighty-one judged (1.0.0) | +62 Elo (+/- 5) at 40,000 nodes per move, 8,000 games ([`docs/lab.md`](lab.md)) |
| Automatic tuning of 51 settings of the search (1.0.0) | +12 Elo (+/- 5) at 40,000 nodes per move, 8,000 games ([`docs/lab.md`](lab.md)) |
| The ideas and the tuning together on the real clock, 40 moves in 20 s, same net | +72 Elo (+/- 5), 4,000 games with 8 MB tables, none lost on time |
| **Rictus 1.0.0 against 0.9.0** | +152 Elo (+/- 11) at 40 moves in 20 s, +146 (+/- 12) at 10+0.1, +150 (+/- 11) at 20 s without increment, 1,000 games each with 8 MB tables; no game lost on time |
| Continuation history at one ply; best move of an aborted iteration (0.8.1, kept as a safe change); one legal move answered at depth 1 (0.8.1) | +1 (+/- 8), +2 (+/- 7), +0 (+/- 12) Elo: no measurable gain |
