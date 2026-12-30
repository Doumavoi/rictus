# Credits

Rictus is an independent implementation. It uses publicly documented techniques, credited here by name; no code from other chess
engines is used.

## Techniques

All of them are public: described on the [chessprogramming wiki](https://www.chessprogramming.org), in papers, on the TalkChess forum or in Stockfish's development notes; most of the recent
search ideas were first published in one of the last two. The code is ours. The search ideas added after version 0.9 were each written from their description and kept because they won in Rictus's
own games ([`docs/lab.md`](docs/lab.md)).

### Board and moves

- Bitboards, magic bitboards, perft, Zobrist hashing, moves generated in stages.
- Static exchange evaluation (SEE): the "swap list" of the wiki, with its early cut; pinned pieces take no part in it.
- Magic numbers are searched by the program itself at start-up, with the public method of Tord Romstad's "Looking for Magics" (sparse random candidates, high-bits rejection), the carry-rippler
  enumeration of subsets and a xorshift generator (George Marsaglia).
- Zobrist keys come from the SplitMix64 generator (Guy Steele, Doug Lea, Christine Flood; public-domain version by Sebastiano Vigna).

### Search

- **Frame**: iterative deepening, alpha-beta / principal variation search, quiescence search, aspiration windows (the upper side is brought down after a fail low), Lazy SMP, and a clock that
  looks at how the nodes are shared between the root moves.
- **Transposition table**: the main-line bit; the table's score used as evaluation for pruning and in quiescence; a node that fails low keeps the old move; a fail high taken from a slightly
  shallower score far above beta ("small ProbCut"). Entries keep 16 bits of the key beside those of their address, which is common too (Stockfish's have 10 bytes and keep the evaluation;
  ours have 8 and do not, eight to a cache line).
- **Pruning**: null move, only above beta by a margin; reverse futility, with a larger margin when a piece is attacked by a lesser one; futility; late moves; by history; by static exchange, for
  checks as well; mate distance; promotions to less than a queen left out.
- **Quiescence**: [quiet checks on its first ply](https://www.chessprogramming.org/Quiescence_Search), and the answers to them; [delta pruning](https://www.chessprogramming.org/Delta_Pruning), here as "only captures that win
  material" once it starts far below alpha.
- **Reductions**: late move reductions, which look at the histories below too, also for losing captures, smaller where the main line once went; [internal iterative reductions](https://talkchess.com/viewtopic.php?p=855903) (Ed Schröder,
  for Rebel), only where a score or a fail high is expected (a refinement credited to Michael Chaly).
- **Extensions**: singular extensions (a verification search with the hash move excluded, with multi-cut; written from its description), two plies instead of one for a move far more singular than the others ("double
  extensions"), none for a mere check.
- **Move ordering**: MVV-LVA; histories with a bounded update ("gravity"): of quiet moves, split by which of their two squares the enemy attacks, and by the last move and the move before it
  (countermove and continuation history); a reward for the parent's move when nothing answers it; a reward or penalty for a move by the change of static evaluation it brings; a better or worse
  place for a piece attacked by a lesser one; a better place for a quiet move that leaves the square where the null move was punished, since a null move shows the threat.
- **Correction of the evaluation**: it is moved by its usual error in positions with the same pawns, the same pieces or the same last two moves
  ([first used](https://www.chessprogramming.org/Static_Evaluation_Correction_History) in the engine Caissa, by its author Witek902, and for the last two moves in Motor, by Martin Novák). The learning
  rate (depth + 1, at most 16, out of 256) and the 16,384 entries are the usual ones. The evaluation also shrinks as the pieces go.
- **Repetitions**: seeing one a move before it happens is an idea published by Marcel van Kervinck ("upcoming repetition", with cuckoo tables); Rictus finds the move in another way, by comparing
  the occupied squares of the two positions.

### Four ways to save time

They come from the comparison with Stockfish told under Tools; Stockfish, among others, uses each of them in its own form. The code is ours.

- In check, making only the moves that can stop it ([check evasions](https://talkchess.com/viewtopic.php?p=398797)).
- Not making the quiet moves that would all be pruned; Rictus still makes those that give check ([move count based pruning](https://www.chessprogramming.org/Futility_Pruning)).
- Testing the legality of a move only when it can uncover its king ([pseudo-legal moves](https://www.chessprogramming.org/Pseudo-Legal_Move)).
- Asking for the hash table's line with the hash of the next position, before the move is played ([speculative prefetch](https://talkchess.com/viewtopic.php?p=589959), Peter Österlund).

### Network and training

- NNUE (efficiently updatable neural network): concept by Yu Nasu. The older hand-written evaluation is a tapered one.
- The "Lizard SCReLU" order of multiplication, (v * w) * v, in the vector code of the output: Liam McGuire, in the Lizard engine.
- The first layer is remembered for each zone of the king, so that a king that goes back to a zone only pays for what changed since: the "Finny tables"
  [introduced by Finn Eggers](https://www.chessprogramming.org/NNUE), an author of Koivisto.
- Inputs that depend on the king's square and are mirrored, and the layered network of `src/layers.rs` (the two halves of each accumulator multiplied together, small layers with one set of
  weights per number of pieces, a first layer in bytes that skips the groups of four zero inputs, neurons reordered by `tools/order.py` so that more groups are zero): the public NNUE document of
  the nnue-pytorch project (Tomasz Sobczyk and contributors). The sizes 16 and 32 of the small layers are the usual ones.
- Labels that average the scores to come: the TD(lambda) method of Richard Sutton. Correcting the results of games with endgame tables is a common practice of the projects that train on their
  own games.

### Tests and tuning

- SPRT, the sequential test between two versions; SPSA, the tuning method of James Spall.
- The settings of the search are in `src/par.rs`. 51 of them were tuned on Rictus's own games (2026-12-23, then 2026-12-29 and 30, [`docs/lab.md`](docs/lab.md)).
- Several had started from values that are common knowledge because Stockfish uses or used them:

  | Setting | Started from | Now |
  |---|---|---|
  | replacement rule of the hash table: plies; per search of age | 4; 8 | 4; 7 |
  | late-move count | 3 + depth squared | 2.62 + 0.28 depth squared |
  | exchange margin of quiet moves, times depth squared | 25 | 7 |
  | singular extensions: depth; window per ply | 7; 2 | 5; 1.61 |
  | singular extensions: how much shallower the table entry may be | 3 plies | 3 plies |
  | "small ProbCut" | 4 plies | 4 plies |

  These 3 plies and 4 plies came out of both tunings unchanged. The other settings were chosen for Rictus.

## Tools (not part of Rictus, used for development and testing)

- **bullet** (Jamie Whiting, MIT licence): NNUE trainer.
  `tools/trainer/src/main.rs` is adapted from bullet's own examples (`examples/progression`, copyright (c) 2023 Jamie Whiting, MIT licence,
  text in `tools/trainer/LICENSE-bullet`).
- **fastchess** (Disservin and contributors): engine-versus-engine matches and SPRT.
- **Opening books** from the official-stockfish/books repository (UHO), used only for testing.
- **Stockfish**: a binary opponent, to anchor strength measurements. On 2026-12-26 its source was also read and a copy with counters built, to compare the speed
  of the two programs; the four ways to save time above come from that comparison and were written for Rictus. None of its code or data is used.
- **Reckless**: parts of its source were looked at the same day, to compare: the sizes of its network, the shape of its evaluation formula, the order of two steps of its search. No code or number
  was taken from it. One idea already tried here, the evaluation that shrinks as the pieces go, got a second trial after that.
- **Cute Chess**: graphical interface for playing against Rictus.

## Authorship

Almost all code was written by Claude (Anthropic) under the direction of the project owner, starting 2026-12-18. See `README.md`.

## Optional library (not in the default build, but in the released programs; licences in `THIRD-PARTY.txt`)

- Syzygy tablebase probing, Cargo feature `syzygy`: `pyrrhic-rs` (MIT, a Rust translation of Pyrrhic; lineage: Ronald de Man's Syzygy prober,
  Fathom by basil, modifications by Jon Dart and Andrew Grant).

## Logo

`assets/rictus-logo.png` and `assets/rictus-logo-512.png`: generated with an AI image tool (Gemini, Google) on 2026-12-19 from a prompt written for this project, then cropped and
resized. Not derived from another logo: a reverse-image search (2026-12-30) found none with the same drawing.
