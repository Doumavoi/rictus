# The lab: measuring and tuning search settings

(The command `rictus lab` is in `src/lab.rs`.)

The lab plays engine against engine inside one process, on a clock that counts nodes. Results do not depend on the machine or on what else it is doing, so
the lab can run next to a training or anything else. **It is a screening tool: nothing is adopted on its word alone** (see the lesson below).

```
cargo build --release --features lab          # every setting of src/par.rs becomes adjustable, also as a UCI option
$env:RICTUS_TOOLS = "C:\...\chess-tools"      # where books\UHO_4060_v4.epd is
rictus lab match  A B <pairs> <threads> <limit>          # Elo of A against B
rictus lab factor <spec> <pairs> <threads> <limit> <out> [first pair]  # many changes at once: the way to test ideas
rictus lab spsa   <spec> <pairs> <threads> <limit> <out> [rate]  # tunes many numbers at once
rictus lab cost   <spec> [rounds]                        # time per node of each change
rictus lab labels <records> <games> <threads> <deep nodes> <spec> # how good the generator's scores are
```

- **Settings** are written `RFP_M=80,LMR_H=250`; `-` means the defaults; `net=FILE` plays another net of the same width.
- **Limits**: `20000` nodes per move; `8000+80@250` a clock of 8 s + 80 ms at 250 nodes per ms; `40/9000@250` 9 s for every 40 moves.
  With nodes per move every search starts from empty histories and corrections: only a clock shows what is kept from one move to the next, good or bad.
- **factor spec**: one change per line, and an optional `base NAME=V,...` for both sides. Every pair gives each change to one side at random, so all changes
  are measured with all the games. The effects are averages over random mixes of the others: test the winners together afterwards.
- **spsa spec**: `NAME start min max step` per line, and the same optional `base`. The step should be worth 2 to 5 Elo. A rate of 0.006 suits 30,000 pairs. `tools/tune.txt` is ready for the next net.
  Checked on a known case: a margin started at 20 instead of 90 came back to 100.
- A game stops when a player has seen itself 600 cp or more behind on three of its moves in a row, or after 16 scores in a row within 10 cp from move 30 on, as in the project's matches: the lab does not see whether a won ending is really won.
- `<out>` is rewritten every 500 pairs; stopping early only costs precision. `spsa` goes on from `<out>` if it is there: delete it to start again.

## Lesson of 2026-12-23: how long the games must be

| Change | very short games (about 10,000 nodes a move) | longer games (`8000+80@250`) | real clock, 8+0.08 |
|---|---|---|---|
| history emptied before every search | +39 +/- 5 | about 0 | -9 +/- 17 |
| the twelve changes of the day together | about +110 (sum) | | +78 +/- 15 |
| the clock rules (stability, node share, falling score), first numbers | +40 (sum) | +28 (sum) | +3 +/- 13 |
| the same rules, numbers centred so that they use as much of the clock as the plain rule | | | **+31 +/- 13** |

`8000+80@250` agrees with the real clock on histories and costs about four times more than the shortest useful games: use it for anything that touches
histories or reductions. Then play the winners on a real clock (fastchess, 8+0.08, quiet machine), and only then change `main`.

**Rules about time cannot be judged in the lab.** A real search goes about six plies deeper: the best move has been stable for longer and has taken more of
the nodes, so the same rule stops earlier. In real games those three rules left 3.1 s on the clock after move 40 where the plain rule left 2.0 (of 8 s):
their gain was lost in unused time. Centred on what real games show (2.0 s left as well), they gain 31 Elo.
Look at the clock left (`-pgnout ... timeleft=true`) whenever such a rule changes.

## Results of the long experiment (`8000+80@250`, 6,000 pairs, +/- 4 Elo each)

What removing or changing each rule does to the search of 2026-12-23:

| Kept: Elo lost without it | | Added: Elo gained | | Tried, not kept | |
|---|---|---|---|---|---|
| late move pruning at 3 + d^2, not 5 + 2 d^2 | 19 | history after our own last move | +10 | history by pawn structure | +6, minus 2.5 % of the time |
| histories kept in a game | 15 | correction of the evaluation | +8 | ProbCut | +5, 28 lines (+1 and +2 in shorter games) |
| (clock: stability of the best move, see above) | (14) | no reverse futility where the main line went | +6 | pruning by history | +5, minus 9 % of the time |
| history from the change of evaluation | 14 | the table's score as evaluation | +6 | razoring | +3 |
| pruning by the reduced depth | 12 | singular extensions from depth 7 | +6 | double extensions | +1 |
| (clock: share of the nodes on the best move, see above) | (12) | one more ply of reduction in cut nodes | +4 | capture history | +2, minus 5 % of the time |
| history split by threats | 10 | killer moves removed | +3 | history emptied before every search | -1 |
| reductions for checks and in check | 9 | | | | |
| pruning on the main line | 6 | | | | |
| reply history; table move rewarded; parent's move rewarded | 6; 5; 6 | | | | |

The ideas tried and rejected are not in this source (tag `lab-all-ideas` of the development repository, each as a setting that is off by default).

## Second round (2026-12-23, `8000+80@250`): twenty-six ideas, three kept

Two experiments: twenty ideas in 4,000 pairs, then the survivors and six new ones in 9,000 pairs with the best idea already in. Elo gained by each, both
waves together (+/- 2.6 when it was in both, 3.1 in the second only, 4.7 in the first only). With twenty-six ideas compared, the best of those that bring
nothing reach about +4 by luck alone: only what stands three standard errors from zero is kept.

| Kept | | Nothing clear | | Harmful | |
|---|---|---|---|---|---|
| the table's score as evaluation in quiescence | +8.7 | "improving" looks four plies back over a check | +3.4 | quiescence futility on captures (margin 150) | -6 |
| fail high from a table score up to 4 plies shallower, 200 cp above beta | +5.8 | evaluation scaled down as the pieces go (25 % with none left) | +2.5 | part of the fail-high excess given back | -8 |
| a coming repetition seen one move ahead | +4.4 | depth corrected by hindsight after a reduction | +2.5 | | |
| | | correction of the evaluation by the last two moves | +2.1 | | |
| | | quiescence tries the evasions of a check | +2.0 | | |
| | | only recaptures and checks after 3 captures in quiescence | +1.5 | | |
| | | two plies less, not one, for a table move that merely fails high | +1.5 | | |
| | | reductions for losing captures; more reduction in a cut node without table move | +1.4; +1.3 | | |
| | | less reduction where the main line went, or when the correction is large; evaluation scaled by the 50-move counter | 0 to +1 | | |
| | | IIR with a shallow table move; cut-node rules for null move and singular moves; stand pat stored; reductions from the second move; deeper re-search; reduction by the number of fail highs; no extension in check | -4 to +1 | | |

The scaled evaluation has another flaw: the generator would write scaled scores, the next net would learn them, and the search would scale them again.

Their code is not in this source (tags `lab-ideas-2` and `lab-ideas-3` of the development repository).

## Tuning of 37 numbers (2026-12-23)

`rictus lab spsa`, 32,000 pairs at `8000+80@250` in 2 h 44 min on 14 threads, rate 0.006, all the margins, reductions, history and table numbers of `src/par.rs` at once (not the clock's).
It started close to the hand-picked numbers. The mean of its last ten points (5,000 pairs) was then played against the hand-picked ones, in games that had no part in the tuning:

| Tuned numbers against the hand-picked ones | Elo |
|---|---|
| `8000+80@250`, the length they were tuned at | +51.7 +/- 5.4, 6,000 games |
| `64000+640@250`, eight times more nodes | +45.2 +/- 8.1, 2,000 games |

The rule was written before the results: they stay only if the first interval is above 0 and the second match still shows a quarter of the gain. What moved most: late move pruning
twice as early at depth, futility margins and the exchange margin of quiet moves about halved, singular extensions from depth 5, a narrower aspiration window, larger history bonuses.
The lab counts nodes, not time: with these numbers a node takes 2 % longer (+/- 2 %), about 2 Elo to take off.

## The long experiment on ideas (2026-12-24 to 29): twenty-four kept of the eighty-one judged

One long experiment (`rictus lab factor`): every pair of games gives each idea to one side at random. 52,000 pairs at `8000+80@250`, then 26,800 pairs in games four times
longer, half on each of two machines. The rule was written before the results were read: an idea stays if, its price in time taken off, it gains 2 Elo in the long games with the
whole interval above 0, or 2 Elo in the short ones and more than 0 in the long ones.

| Kept | Elo, long games (+/- 1.7 to 2.5) |
|---|---|
| pruning by exchange for checks too | +11.1 |
| quiet checks on the first ply of quiescence, and the answers to them | +7.1 |
| correction of the evaluation by the last two moves | +6.9 |
| two plies for a move far more singular than the others | +6.5 |
| pruning by history | +6.1 |
| evaluation that shrinks as the pieces go | +5.3 |
| pinned pieces left out of the exchanges | +4.6 |
| only captures that win material when quiescence starts far below alpha | +4.3 |
| promotions to less than a queen left out | +4.0 |
| smaller reductions where the main line once went; reductions for losing captures | +3.4; +2.4 |
| the correction: weighs 75 %; learns faster, most of all in a new slot | +3.1; +2.3, +2.6 |
| no extension for a mere check | +3.0 |
| a quiet move that leaves the square where the null move was punished comes earlier | +3.0 |
| internal iterative reduction only where a score or a fail high is expected | +2.2 |
| the window's upper side brought down after a fail low; a node that fails low keeps the table's move | +1.9; +1.6 |
| a null move only above beta by a margin; a shallower search for singular moves | +1.8; +1.8 |
| larger margin of reverse futility, and another place in the list, for a piece attacked by a lesser one | +1.6; +0.9 |

All together against none of them, in new games of 40,000 nodes a move: **+62.1 +/- 4.8** (8,000 games). Their separate gains add up to 88: they overlap. A node takes 9 % longer.
What did not help: more reduction for each ply of depth beyond the sixth (-12.7), the answer looked up in the table one move further (-4.2), evaluation margins from the size of the
correction (-2.3), and 54 more within 4 Elo of zero.
Eighty-one is the number judged to the end. About thirty others had left the lists before, because they could no longer reach the rule, and the clearest losers are among them:
a reward for the best move of a node that ends with an exact score (-41), the parent's rewards given to the reply histories too (-15), razoring (-10), a table score that cuts only on
the expected side (-9), a penalty for the parent's quiet move when the table refutes it (-8). The twenty-fourth kept idea chose which checks were extended: useless once none is. The code of the others is not in this source (history of the development repository).

## Second tuning: 51 numbers (2026-12-29 and 30)

The numbers of the kept ideas and those of 2026-12-23 together, on the kept ideas and a net close to that of 1.0.0. A first run of 32,000 pairs of short games (`8000+80@250`, 3 h 40), then 17,500 pairs in games four times
longer (`32000+320@250`, 8 h 50 on 14 threads, rate 0.003) that started from its result. The mean of the last ten points was then played against the numbers of before both runs, in 8,000 new
games of 40,000 nodes a move: **+11.9 +/- 4.6** (the rule, written before: a mean of 0 or more and they go in). What moved most: late move pruning again almost twice as early at depth, the
exchange margin of quiet moves halved again, a larger margin of reverse futility for a piece attacked by a lesser one, a double extension for a move less singular than before.
Two numbers met a limit on their way. The first was seen during the run and its range widened; the other (`SEQ_M`) ended close to its limit, which is lower now in `tools/tune.txt`.

Ideas and tuned numbers together against neither, same net, on the real clock at 40 moves in 20 s: **+71.5 +/- 5.3**, 4,000 games, none lost on time. At equal time they search 9 % fewer nodes a second
and end 1.5 plies deeper.
