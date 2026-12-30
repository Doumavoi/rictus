"""Loss of trained nets by number of pieces, with the trainer's own weights and as the engine plays them: rounding to whole numbers must cost nothing (0.1 % is
usual; on 2026-12-24 a wrong conversion had cost 1.7 %, 20 % with few pieces, and nobody saw it in the total).
    python tools/netloss.py <engine program of that width> <positions.txt> <positions per group> <checkpoint folder>...
Positions as `rictus pack` writes them for the held-out games. Any net of tools/trainer with 8 output buckets. Needs numpy."""
import os, re, subprocess, sys, tempfile
import numpy as np

LAYOUT = {1: [0] * 32, 2: [0] * 8 + [1] * 24, 4: [0, 0, 0, 1, 0, 0, 0, 1] + [2] * 8 + [3] * 16, 8: [0, 1, 2, 3, 4, 4, 5, 5] + [6] * 8 + [7] * 16}  # nnue::kb_layout
SCALE = 180  # nnue::SCALE
sigmoid = lambda x: 1 / (1 + np.exp(-x))
unit = lambda x: np.clip(x, 0, 1)


def weights(folder):
    data, w, i = open(folder + '/optimiser_state/weights.bin', 'rb').read(), {}, 0
    while i < len(data):  # name, line feed, length on 8 bytes, 32-bit floats
        end = data.index(b'\n', i)
        n = int.from_bytes(data[end + 1:end + 9], 'little')
        w[data[i:end].decode()] = np.frombuffer(data, '<f4', n, end + 9)
        i = end + 9 + 4 * n
    h = len(w['l0b'])
    w['l0w'] = w['l0w'].reshape(-1, h)
    if 'l0f' in w:
        w['l0w'] = w['l0w'] + np.tile(w['l0f'].reshape(-1, h), (len(w['l0w']) // 768, 1))
    return w


def inputs(fen, kb, mirrored):
    """The input columns of a position, for the side to move then for the other one."""
    board, stm = fen.split()[:2]
    pieces, sq = [], 56
    for c in board:
        if c == '/': sq -= 16
        elif c.isdigit(): sq += int(c)
        else:
            pieces.append((c.isupper(), 'PNBRQK'.index(c.upper()), sq))
            sq += 1
    out = []
    for white in (stm == 'w', stm != 'w'):
        flip = 0 if white else 56
        king = next(s for w, t, s in pieces if t == 5 and w == white) ^ flip
        flip ^= 7 if mirrored and king % 8 > 3 else 0
        file = min(king % 8, 7 - king % 8)
        bucket = LAYOUT[kb][king // 8 * 4 + file]
        out.append([768 * bucket + (0 if w == white else 384) + 64 * t + (s ^ flip) for w, t, s in pieces])
    return out


def output(w, sides, k):
    h = len(w['l0b'])
    us, them = (np.stack([w['l0w'][x].sum(0) for x in side]) + w['l0b'] for side in sides)
    if 'l2w' not in w:
        return np.concatenate([unit(us) ** 2, unit(them) ** 2], 1) @ w['l1w'].reshape(2 * h, 8)[:, k] + w['l1b'][k]
    x = np.concatenate([unit(a[:, :h // 2]) * unit(a[:, h // 2:]) for a in (us, them)], 1)
    for layer, act in (('l1', True), ('l2', True), ('l3', False)):
        n = len(w[layer + 'b']) // 8
        x = x @ w[layer + 'w'].reshape(x.shape[1], 8 * n)[:, n * k:n * (k + 1)] + w[layer + 'b'][n * k:n * (k + 1)]
        x = unit(x) ** 2 if act else x
    return x[:, 0]


engine, path, per_group, folders = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4:]
groups = [[] for _ in range(8)]
for line in open(path):
    groups[min(7, (sum(c.isalpha() for c in line.split(' ', 1)[0]) - 2) // 4)].append(line)
nets = [weights(f) for f in folders]
total = np.zeros((2, len(nets)))
print('pieces  ' + ''.join('%28s' % os.path.basename(f.rstrip('/\\')) for f in folders) + '   (own weights, as played)')
for k, lines in enumerate(groups):
    share, lines = len(lines), lines[::max(1, len(lines) // per_group)][:per_group]
    if not lines: continue
    parts = [l.split(' | ') for l in lines]
    sign = np.array([1 if p[0].split()[1] == 'w' else -1 for p in parts])
    score, result = sign * np.array([float(p[1]) for p in parts]), .5 + sign * (np.array([float(p[2]) for p in parts]) - .5)
    target = .5 * result + .5 * sigmoid(score / SCALE)
    with tempfile.NamedTemporaryFile('w', suffix='.txt', delete=False, newline='\n') as f:
        f.writelines(lines)
    own, played = [], []
    for w, folder in zip(nets, folders):
        kb, mirrored = len(w['l0w']) // 768, 'l0f' in w
        fens = [inputs(p[0], kb, mirrored) for p in parts]
        own.append(((sigmoid(output(w, ([x[0] for x in fens], [x[1] for x in fens]), k)) - target) ** 2).mean())
        said = subprocess.run([engine, 'nnloss', folder + '/quantised.bin', f.name, '0.5'], capture_output=True, text=True)
        found = re.search(r'blended loss ([\d.]+)', said.stdout)
        played.append(float(found[1]) if found else sys.exit(said.stderr))
    os.remove(f.name)
    total += share * np.array([own, played])
    print('%2d-%2d   ' % (4 * k + 2, min(32, 4 * k + 5)) + ''.join('  %.5f %.5f (%+5.1f %%)' % (a, b, 100 * (b / a - 1)) for a, b in zip(own, played)), flush=True)
total /= sum(map(len, groups))
print('all     ' + ''.join('  %.5f %.5f (%+5.1f %%)' % (a, b, 100 * (b / a - 1)) for a, b in total.T))
