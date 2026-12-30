# Development

## Build

| To get | Command |
|---|---|
| the normal program | `cargo build --release` |
| endgame tables (adds one library, `pyrrhic-rs`) | `cargo build --release --features syzygy` |
| the two programs of the releases page, built and checked (Windows) | `tools/release.ps1 -Features syzygy` |
| a Linux program that needs nothing from the system, as fast as the normal one | `RUSTFLAGS="-C target-feature=+crt-static" cargo build --release --target x86_64-unknown-linux-gnu` |
| the lab, where every setting can be changed ([how to use it](lab.md)) | `cargo build --release --features lab` |

## UCI options

| Option | Default | Range | What it does |
|---|---|---|---|
| `Hash` | 16 | 1 - 262144 MB | Transposition table size. |
| `Threads` | 1 | 1 - 512 | Search threads (Lazy SMP). |
| `Move Overhead` | 30 | 0 - 5000 ms | Time kept back on every move for the interface and the network. |
| `SyzygyPath` | empty | a folder | Syzygy endgame tables. Only in a build with `--features syzygy`, like the released programs. |
| `UseNNUE` | true | true / false | `false` switches to the older hand-written evaluation (kept for testing). |
| `EvalFile` | empty | a file | Plays with the network of a file, of the same shape as the one inside (kept for testing). |

## Tests

```
cargo test --release                            # rules, search, network
python tools/fuzz.py target/release/rictus 60   # random commands for a minute
rictus bench 13                                 # nodes of a fixed search
rictus perft 6                                  # move generator
```

`bench` must give the same number when only the speed changes. `fuzz.py` needs python-chess; it sends random commands, positions and clocks.

`tools/sprt.ps1` plays a new build against an old one with [fastchess](https://github.com/Disservin/fastchess), `tools/gauntlet.ps1` plays engines of known strength.
fastchess and the opening book live outside the repository, in `$env:RICTUS_TOOLS` (default: a `chess-tools` folder next to the repository).

## Where things are

| Files | What is inside |
|---|---|
| `src/main.rs` | the UCI protocol and the command line |
| `src/board.rs`, `src/bitboard.rs`, `src/movegen.rs`, `src/zobrist.rs` | positions, attack tables, moves, hash keys |
| `src/search.rs`, `src/tt.rs` | the search and the clock, the table shared by the threads |
| `src/par.rs` | the settings of the search, in one place |
| `src/nnue.rs` | the network: `(4 king zones x 768 -> 1024) x 2 -> 8`, mirrored so that the king is always on the same half, SCReLU, 16-bit whole numbers |
| `src/tb.rs` | endgame tables |
| `src/datagen.rs`, `src/pack.rs` | games of the engine against itself (`rictus datagen`), then one shuffled training file (`rictus pack`) |
| `src/lab.rs` | matches between two settings and automatic tuning |
| `src/analyze.rs` | error of a network on a file of positions |
| `src/layers.rs`, `src/eval.rs` | networks with more layers (research), the older hand-written evaluation |
| `tools/trainer` | training of the network, with [bullet](https://github.com/jw1912/bullet) |
