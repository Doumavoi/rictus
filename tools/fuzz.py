"""Throws random commands and positions at the engine until the time is up; a failure can be replayed from its number.
    python tools/fuzz.py <engine> [seconds] [first number] [slack in ms] [option=value ...]      (needs python-chess)
Each session starts the engine and mixes good commands, damaged ones and commands in the wrong order, with 1 to 4 threads. Required: no crash, no panic,
an answer to `isready` even during a search, one `bestmove` per `go`, in time, legal whenever the position is, the first move of the last line shown, and a clean end.
Run it on a normal build, then on one that stops at any overflow or failed assertion:
    RUSTFLAGS="-C target-cpu=x86-64-v3 -C debug-assertions -C overflow-checks" cargo build --release --target-dir target_fuzz"""
import os, queue, random, subprocess, sys, threading, time
import chess


class Failure(Exception):
    pass


class Engine:
    def __init__(self, exe):
        self.p = subprocess.Popen([exe], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.lines, self.sent, self.errors, self.best, self.last, self.shown = queue.Queue(), [], [], 0, '', ''
        self.readers = [threading.Thread(target=lambda: [self.lines.put(l.decode(errors='replace').strip()) for l in self.p.stdout], daemon=True),
                        threading.Thread(target=lambda: [self.errors.append(l.decode(errors='replace').strip()) for l in self.p.stderr], daemon=True)]
        for t in self.readers:
            t.start()

    def send(self, line):
        self.sent.append(line)
        try:
            self.p.stdin.write((line if isinstance(line, bytes) else line.encode()) + b'\n')
            self.p.stdin.flush()
        except OSError:
            raise Failure('the engine is gone')

    def wait(self, word, seconds):
        end = time.time() + seconds
        while True:
            try:
                line = self.lines.get(timeout=max(0.001, end - time.time()))
            except queue.Empty:
                raise Failure(f'no {word} within {seconds:.2f} s')
            if ' pv ' in line:
                self.shown = line.split(' pv ')[1].split()[0]
            if line.startswith('bestmove'):
                if self.shown not in ('', line.split()[1]):
                    raise Failure(f'{line}, but the last line shown starts with {self.shown}')
                self.best, self.last, self.shown = self.best + 1, line, ''
            if line.startswith(word):
                return line


def played(r, plies):
    """A position reached by random legal moves, and the moves."""
    b = chess.Board()
    for _ in range(plies):
        moves = list(b.legal_moves)
        if not moves:
            break
        b.push(r.choice(moves))
    return b


def placed(r, crowd=False):
    """A position no game reaches: any pieces, promoted ones included, 16 a side at most (more with `crowd`: the engine refuses it)."""
    while True:
        b = chess.Board(None)
        squares, white = r.sample(range(64), 50 if crowd else r.choice([2, 3, 4, 6, 12, 17, 28])), r.choice([.5, .5, 1, 0])
        b.set_piece_at(squares[0], chess.Piece(chess.KING, True))
        b.set_piece_at(squares[1], chess.Piece(chess.KING, False))
        kinds = r.choice([[1, 2, 3, 4, 5], [5], [1], [2, 3], [4, 5]])
        for s in squares[2:]:
            k = r.choice(kinds)
            if k != chess.PAWN or 0 < chess.square_rank(s) < 7:
                b.set_piece_at(s, chess.Piece(k, r.random() < white))
        b.turn = r.random() < .5
        b.halfmove_clock, b.fullmove_number = r.choice([0, 50, 98, 99, 100, 149]), r.choice([1, 80, 900])
        if not (b.status() & (chess.STATUS_OPPOSITE_CHECK | chess.STATUS_PAWNS_ON_BACKRANK)) and crowd == (max(map(chess.popcount, b.occupied_co)) > 16):
            return b


def impossible(r):
    """Pawns on any rank, castling rights and en passant squares at random."""
    f = placed(r).fen().split()
    f[0] = ''.join(r.choice('pP') if c in 'nbrqNBRQ' and r.random() < .2 else c for c in f[0])
    f[2], f[3] = r.choice(['KQkq', '-k', 'Kq', 'Q']), r.choice(['-', 'a8', 'e3', 'h6', 'd3'])
    return 'fen ' + ' '.join(f)


def damaged(r, text):
    s = list(text)
    for _ in range(r.randint(1, 4)):
        i = r.randrange(len(s) + 1)
        s[i:i + r.randint(0, 2)] = r.choice(['', ' ', '9', '/', 'K', 'k', 'P', '-', 'e2e4', '\t', '0', 'é', '99999999999999999999'])
    return ''.join(s).replace('\n', ' ')


def go(r):
    """A `go` command and the seconds it may take (None: until `stop`)."""
    ms = r.choice([0, 1, 5, 20, 80, 200, 400])
    clock = lambda t: (f'go wtime {t} btime {t}' + r.choice(['', ' winc 0 binc 0', ' winc 20 binc 20', ' movestogo 1', ' movestogo 40', ' movestogo 0']), max(t, 60) / 1000)
    return r.choice([lambda: (f'go movetime {ms}', ms / 1000), lambda: clock(ms), lambda: clock(ms), lambda: clock(-r.randrange(9999)), lambda: (f'go nodes {r.choice([0, 1, 100, 30000])}', 2),
                     lambda: (f'go depth {r.randint(1, 6)}', None), lambda: ('go infinite', None), lambda: ('go', None)])()


def session(exe, seed, slack, options=()):
    r, e = random.Random(seed), Engine(exe)
    try:
        e.send('uci')
        e.wait('uciok', 5)
        for o in options:
            e.send('setoption name %s value %s' % tuple(o.split('=', 1)))
        goes = 0
        for _ in range(r.randint(10, 40)):
            if r.random() < .25:
                e.send(r.choice([f'setoption name Threads value {r.randint(1, 4)}', f'setoption name Hash value {r.choice([1, 2, 16, 64])}', f'setoption name Move Overhead value {r.choice([0, 30, 100])}',
                                 'ucinewgame', 'setoption name Hash value -5', 'setoption name Threads value x', 'setoption name', 'setoption value 3', 'setoption name Nothing value 1']))
            if r.random() < .15:
                e.send(r.choice(['', ' ', 'hello', 'stop', 'ponderhit', 'debug on', 'position', 'position fen', 'position startpos moves', 'go wtime', 'x' * 100_000, b'setoption name SyzygyPath value C:\\\xc9lodie\xff', b'\x00\x01\xfe', 'register later', 'position startpos moves e2e5 e7e5']))
                goes += e.sent[-1] == 'go wtime'  # a search without limits
            b = played(r, r.choice([0, 1, 5, 40, 150, 400])) if r.random() < .6 else placed(r)
            fen = b.root().fen()
            text = ('startpos' if fen == chess.STARTING_FEN else 'fen ' + fen) + (' moves ' + ' '.join(m.uci() for m in b.move_stack) if b.move_stack else '')
            if r.random() < .15:  # a damaged position: any answer will do
                e.send('position ' + r.choice([damaged(r, text), damaged(r, 'fen ' + b.fen()), impossible(r), 'fen ' + placed(r, True).fen()]))
                e.send('go nodes 2000')
                goes += 1
            e.send('position ' + text)
            command, limit = go(r)
            started = time.time()
            e.send(command)
            goes += 1
            if r.random() < .2:
                e.send('isready')
                e.wait('readyok', 1 + slack)
            if r.random() < .1:  # the next commands come during the search
                continue
            if limit is None or r.random() < .1:  # a depth may be out of reach among fifty pieces
                time.sleep(r.random() * .1)
                e.send('stop')
                limit = .1
            while e.best < goes:
                e.wait('bestmove', limit + slack)
            move = e.last.split()[1]  # it may have come before `readyok`, in the wait above
            legal = [m.uci() for m in b.legal_moves]
            if move not in (legal or ['0000']):
                raise Failure(f'{move} is not legal in {b.fen()}')
            if time.time() - started > limit + slack:
                raise Failure(f'{command}: {time.time() - started:.2f} s')
        e.send('quit')
        if e.p.wait(5) != 0:
            raise Failure(f'exit code {e.p.returncode}')
        for t in e.readers:  # the last lines may still be on their way
            t.join()
        while not e.lines.empty():
            e.best += e.lines.get().startswith('bestmove')
        if e.best != goes:
            raise Failure(f'{goes} searches, {e.best} answers')
        if any('panicked' in l for l in e.errors):
            raise Failure('panic')
        return goes
    except (Failure, subprocess.TimeoutExpired) as f:
        time.sleep(.2)
        print(f'FAILED, session {seed}: {f}; exit code {e.p.poll()}')
        for l in e.sent[-6:]:
            print('   >', str(l)[:600])
        for l in e.errors[-4:]:
            print('   !', l[:300])
        return None
    finally:
        e.p.kill()


if __name__ == '__main__':
    exe, seconds, seed = os.path.abspath(sys.argv[1]), float((sys.argv + ['60'])[2]) if len(sys.argv) > 2 else 60, int(sys.argv[3]) if len(sys.argv) > 3 else 1
    slack = float(sys.argv[4]) / 1000 if len(sys.argv) > 4 else .3
    end, sessions, searches, failed = time.time() + seconds, 0, 0, 0
    while time.time() < end and failed < 5:
        n = session(exe, seed, slack, sys.argv[5:])
        sessions, searches, failed, seed = sessions + 1, searches + (n or 0), failed + (n is None), seed + 1
    print(f'{sessions} sessions, {searches} searches, {failed} failed; next number {seed}')
    sys.exit(failed > 0)
