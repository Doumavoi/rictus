# Credits

Rictus is an independent implementation. It uses publicly documented techniques, credited here by name; no code from other chess
engines is used.

## Techniques (as described on the chessprogramming wiki and in the literature)

Bitboards and magic bitboards, perft, Zobrist hashing, transposition table, iterative deepening, alpha-beta / principal variation
search, quiescence search, history heuristics, MVV-LVA, static exchange evaluation (SEE), null-move pruning, late move
reductions, reverse futility pruning, futility pruning, aspiration windows, tapered evaluation, SPRT for engine testing,
singular extensions (verification search of the hash move with that move excluded, with multi-cut; public technique, written from its description).
Magic numbers are searched by the program itself at start-up, with the public method of Tord Romstad's "Looking for Magics" (sparse random candidates,
high-bits rejection), the carry-rippler subset enumeration and a xorshift generator (George Marsaglia). Static exchange evaluation follows the
"swap list" description of the chessprogramming wiki, including its early cut.
Also in use: NNUE (efficiently updatable neural network, concept by Yu Nasu), Lazy SMP, mate distance pruning.
The vector code of the network output uses the "Lizard SCReLU" order of multiplication, (v * w) * v, introduced by Liam McGuire in the Lizard engine
and described on the chessprogramming wiki. Move ordering and reductions also learn from: a history of quiet moves split by which of their two squares the
enemy attacks, histories that depend on the last move and on the move before it (countermove and continuation history), a bounded history update
("gravity"), a reward for the parent's move when nothing answers it, and a reward or penalty for a move by the change of static evaluation it brings.
Correction history (the evaluation is moved by its usual error in positions with the same pawns, the same pieces or the same last two moves;
[first used](https://www.chessprogramming.org/Static_Evaluation_Correction_History) in the engine Caissa, by its author Witek902, and for the last two moves in Motor, by Martin Novák), the main-line bit kept in the hash
table, the hash table's score used as evaluation for pruning and in quiescence, a fail high taken from a slightly shallower table score far above beta
("small ProbCut"), moves generated in stages, and the clock that looks at how the nodes are shared between the root moves are public techniques too. Most of
them were first published in Stockfish's development notes or on the TalkChess forum; the code is ours. Seeing a repetition one move before it happens is
an idea published by Marcel van Kervinck ("upcoming repetition", with cuckoo tables); Rictus finds the move in another way, by comparing the occupied squares
of the two positions.
Four ways to save time are public techniques as well, and Stockfish, among others, uses each of them in its own form: in check, making only the moves that can
stop it; not making the quiet moves that would all be pruned (Rictus still makes those that give check); testing the legality of a move only when it can uncover
its king; asking for the hash table's line with the hash of the next position, before the move is played. The code is ours. They are described in public:
[check evasions](https://talkchess.com/viewtopic.php?p=398797), [move count based pruning](https://www.chessprogramming.org/Futility_Pruning),
[pseudo-legal moves](https://www.chessprogramming.org/Pseudo-Legal_Move), [speculative prefetch](https://talkchess.com/viewtopic.php?p=589959) (Peter Österlund).
The first layer of the network is remembered for each zone of the king, so that a king that goes back to a zone only pays for what changed since: these are the
"Finny tables" [introduced by Finn Eggers](https://www.chessprogramming.org/NNUE), an author of Koivisto. The code is ours.
The search ideas that came in after version 0.9 are public techniques too, each written from its description and kept because it won in Rictus's own games:
[internal iterative reductions](https://talkchess.com/viewtopic.php?p=855903) (Ed Schröder, for Rebel), only where a score or a fail high is expected (a refinement
credited to Michael Chaly); two plies, not one, for a move far more singular than the others ("double extensions"); pruning by history; pruning by static exchange
for checks as well, and no extension for a mere check; pinned pieces that take no part in a static exchange; promotions to less than a queen left out;
[quiet checks on the first ply of quiescence](https://www.chessprogramming.org/Quiescence_Search), and the answers to them;
[delta pruning](https://www.chessprogramming.org/Delta_Pruning), here as "only captures that win material" once quiescence starts far below alpha; reductions for losing
captures, and smaller ones where the main line once went; a null move only above beta by a margin; a larger margin of reverse futility, and a better or worse
place in the list, for a piece attacked by a lesser one; a better place for a quiet move that leaves the square where the null move was punished, since a null move
shows the threat; the upper side of the aspiration window brought down after a fail low; a node that fails low keeps the table's old move; an evaluation that
shrinks as the pieces go.
Hash table entries that keep 16 bits of the key beside those of their address are common too (Stockfish's have 10 bytes and keep the evaluation; ours have 8 and
do not, eight to a cache line).
The layered network (`src/layers.rs`): the two halves of each accumulator multiplied together, small layers with one set of weights per number of pieces, a
first layer in bytes that skips the groups of four zero inputs, and the neurons reordered so that more groups are zero (`tools/order.py`) are described in the
public NNUE document of the nnue-pytorch project (Tomasz Sobczyk and contributors); inputs that depend on the king's square and are mirrored come from the same
place. The sizes 16 and 32 of the small layers are the usual ones; the code is ours. Labels that average the scores to come are the
TD(lambda) method of Richard Sutton; correcting the results of games with endgame tables is a common practice of the projects that train on their own games.
The learning rate of the correction history (depth + 1, at most 16, out of 256) and its 16,384 entries are the usual ones of the engines that have it.
Zobrist keys come from the SplitMix64 generator (Guy Steele, Doug Lea, Christine Flood; public-domain
version by Sebastiano Vigna).

Numbers: every setting of the search is in `src/par.rs`. 51 of them were tuned on Rictus's own games (SPSA, the method of James Spall, 2026-12-23, then 2026-12-29 and 30, `docs/lab.md`). Several had started from values that are
common knowledge because Stockfish uses or used them: the replacement rule of the hash table (4 plies, 8 per search of age, 3 and 4 after the first tuning, now 4 and 7), the late-move count (3 + depth squared, now
2.62 + 0.28 depth squared), the exchange margin of quiet moves (25 times depth squared, now 7), the conditions of singular extensions (depth 7 and a window of 2 per ply, now 5 and
1.61; a table entry at most 3 plies shallower) and the 4 plies of "small ProbCut". These 3 plies and 4 plies came out of both tunings unchanged. The others were chosen for Rictus.

## Tools (not part of Rictus, used for development and testing)

- **bullet** (Jamie Whiting, MIT licence): NNUE trainer.
  `tools/trainer/src/main.rs` is adapted from bullet's own examples (`examples/progression`, copyright (c) 2023 Jamie Whiting, MIT licence,
  text in `tools/trainer/LICENSE-bullet`).
- **fastchess** (Disservin and contributors): engine-versus-engine matches and SPRT.
- **Opening books** from the official-stockfish/books repository (UHO), used only for testing.
- **Stockfish**: a binary opponent, to anchor strength measurements. On 2026-12-26 its source was also read and a copy with counters built, to compare the speed
  of the two programs; the four ways to save time above come from that comparison and were written for Rictus. None of its code or data is used.
- **Cute Chess**: graphical interface for playing against Rictus.

## Authorship

Almost all code was written by Claude (Anthropic) under the direction of the project owner, starting 2026-12-18. See `README.md`.

## Optional library (not in the default build, but in the released programs; licences in `LICENSE-THIRD-PARTY.txt`)

- Syzygy tablebase probing, Cargo feature `syzygy`: `pyrrhic-rs` (MIT, a Rust translation of Pyrrhic; lineage: Ronald de Man's Syzygy prober,
  Fathom by basil, modifications by Jon Dart and Andrew Grant).

## Logo

`assets/rictus-logo.png` and `assets/rictus-logo-512.png`: generated with an AI image tool (Gemini, Google) on 2026-12-19 from a prompt written for this project, then cropped and
resized. Not derived from another logo: a reverse-image search (2026-12-30) found none with the same drawing.
