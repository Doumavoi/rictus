"""Endgame tables through UCI, checked with an independent reader (python-chess).

    cargo build --release --features syzygy
    python tools/tbcheck.py target/release/rictus.exe <syzygy directory> [positions=2000]

Random legal positions of 3 to 5 pieces, with a running fifty-move counter: in a game on the clock the engine's move must keep the result, a win
must be played by one of the shortest ways, and the printed score must have the right sign.
"""
import os
import random
import subprocess
import sys

import chess
import chess.syzygy


def random_board(rng):
    while True:
        b = chess.Board(None)
        pieces = [chess.Piece(chess.KING, True), chess.Piece(chess.KING, False)]
        pieces += [chess.Piece(rng.choice([1, 1, 2, 3, 4, 5]), rng.random() < 0.5) for _ in range(rng.randint(1, 3))]
        for sq, p in zip(rng.sample(range(64), len(pieces)), pieces):
            b.set_piece_at(sq, p)
        b.turn, b.halfmove_clock = rng.random() < 0.5, rng.choice([0, 0, 3, 20, 60])
        if b.is_valid() and not b.is_game_over():
            return b


def distance(tb, b, move):
    """Half-moves until the counter is reset or mate if `move` is played, above 100 when it wins too late, None when it does not win."""
    zeroing = b.is_zeroing(move)
    b.push(move)
    mate, dtz = b.is_checkmate(), 0 if b.is_game_over() else tb.probe_dtz(b)
    b.pop()
    if mate:
        return 1
    return None if dtz >= 0 else (1 if dtz > -100 else 101) if zeroing else 1 - dtz


def main():
    exe, path, wanted = os.path.abspath(sys.argv[1]), sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 2000
    tb, rng = chess.syzygy.open_tablebase(path), random.Random(1)
    p = subprocess.Popen([exe], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)

    def ask(cmd, until):
        p.stdin.write(cmd + "\n")
        p.stdin.flush()
        lines = []
        while not lines or not lines[-1].startswith(until):
            line = p.stdout.readline()
            if not line:
                sys.exit("the engine stopped")
            lines.append(line.strip())
        return lines

    if not any("SyzygyPath" in x for x in ask("uci", "uciok")):
        sys.exit("this build has no SyzygyPath option: build with --features syzygy")
    p.stdin.write(f"setoption name SyzygyPath value {path}\n")
    count, bad = {"win": 0, "draw": 0, "loss": 0}, 0
    for _ in range(wanted):
        b = random_board(rng)
        dtz, clock = tb.probe_dtz(b), b.halfmove_clock
        # a win only counts if the counter can still be reset in time
        kind = "draw" if dtz == 0 or abs(dtz) + clock > 100 else "win" if dtz > 0 else "loss"
        lines = ask(f"position fen {b.fen()}\ngo wtime 60000 btime 60000", "bestmove")  # only a game on the clock plays from the tables
        score = next((int(x.split(" score cp ")[1].split()[0]) if " score cp " in x else 30000 * (1 if int(x.split(" score mate ")[1].split()[0]) > 0 else -1) for x in reversed(lines) if " score " in x), None)
        move = chess.Move.from_uci(lines[-1].split()[1])
        why = ""
        if move not in b.legal_moves:
            why = "illegal move"
        else:
            if kind == "win":
                best = min(d for d in (distance(tb, b, m) for m in b.legal_moves) if d)
                if distance(tb, b, move) != best:
                    why = f"distance {distance(tb, b, move)} after this move, the best is {best}"
            b.push(move)
            after = 0 if b.is_game_over() else tb.probe_dtz(b)
            if kind == "draw" and after > 0 and after + b.halfmove_clock <= 100:
                why = f"a draw becomes a loss ({dtz} -> {after})"
            b.pop()
            if score is None or kind == "win" and score < 10000 or kind == "loss" and score > -10000 or kind == "draw" and abs(score) > 10000:
                why = why or f"score {score} for a {kind} (distance {dtz}, counter {clock})"
        count[kind] += 1
        if why:
            bad += 1
            print(f"{b.fen()} {move}: {why}")
    p.stdin.write("quit\n")
    p.stdin.close()
    print(f"{wanted} positions {count}, {bad} wrong")
    sys.exit(bad > 0)


if __name__ == "__main__":
    main()
