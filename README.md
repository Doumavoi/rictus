<p align="center">
  <img src="assets/rictus-logo.png" width="200" alt="Rictus logo: a grinning knight">
</p>

<h1 align="center">Rictus</h1>

<p align="center">
  A chess engine written from scratch in Rust, with a neural network trained only on its own games.
</p>

<p align="center">
  <a href="https://github.com/Doumavoi/rictus/releases">Download</a> ·
  <a href="https://lichess.org/@/RictusChess">On Lichess</a> ·
  <a href="docs/strength.md">Strength</a> ·
  <a href="docs/development.md">Development</a> ·
  <a href="CREDITS.md">Credits</a>
</p>

## Strength

About **3540** with one thread and **3600** with four, on the scale of the [CCRL 40/15](https://www.computerchess.org.uk/ccrl/4040/) list.
This is an estimate (+/- 30 at least, less sure with four) from 2,000 games against engines of that list. Rictus is not on any rating list yet. [The games and the method](docs/strength.md)

## Download

For Windows 10 or later, 64-bit, on the [releases page](https://github.com/Doumavoi/rictus/releases) (the first ones arrive on 31 December 2026). Two programs:

- the one named `avx2` is faster, and runs on nearly every computer (Intel Core since 2013, AMD Ryzen);
- the other runs on any 64-bit processor.

There is nothing to install, the network is inside. On Linux, [build it](#build).

## Use

Rictus has no board of its own. Add it as a UCI engine in a chess program such as [En Croissant](https://encroissant.org), [Cute Chess](https://github.com/cutechess/cutechess) or [Arena](http://www.playwitharena.de).

| Option | Default | What it does |
|---|---|---|
| `Hash` | 16 | Memory for the search, in MB. Give it 256 or more for long games. |
| `Threads` | 1 | Search threads. Use at most the number of physical cores. |
| `Move Overhead` | 30 | Milliseconds kept back on every move. Raise it on a slow link or a busy machine. |
| `SyzygyPath` | empty | Folder of Syzygy endgame tables, if you have them. |

It has no opening book and does not think on the opponent's time.

## Build

Rust 1.89 or later, on Windows or Linux. No other dependency.

```
git clone https://github.com/Doumavoi/rictus
cd rictus
cargo build --release
```

The program is `target/release/rictus`. Add `--features syzygy` to read endgame tables.

## How it works

- **Search**: alpha-beta (principal variation search), with all the threads sharing one table of the positions already seen.
- **Evaluation**: a neural network (NNUE) with 1024 neurons for each side, four zones for the king and eight outputs chosen by the number of pieces.
- **Training**: 2.1 billion positions from about 19 million games of Rictus against itself. Each network plays the games that train the next one.
- **Tests**: ideas are judged on games, by the thousand. Those that lost are listed too, in [the lab](docs/lab.md).

## Who made it

Almost all of the code was written by Claude (Anthropic) under the direction of the project owner, Doumavoi, starting on 2026-12-18.
No code, data or evaluation from another chess engine is used. The published techniques, the tools and the libraries are named in [`CREDITS.md`](CREDITS.md). The logo was generated with Gemini (Google).

## License

[GPL-3.0-or-later](LICENSE). Copyright (C) 2026 Doumavoi. Libraries inside the released programs: [`LICENSE-THIRD-PARTY.txt`](LICENSE-THIRD-PARTY.txt).
