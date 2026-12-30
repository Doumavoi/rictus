"""Reorders the neurons of a layered net so that those seldom active stand together: the engine skips every group of four products that are all zero. The net
computes exactly the same (check: the same `bench` through EvalFile).  order.py <net> <hidden> <king buckets> <positions, one FEN per line> <out>"""
import sys
import numpy as np
net, H, kb, fens, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5]
LAYOUT = {1: [0] * 32, 2: [0] * 8 + [1] * 24, 4: [0, 0, 0, 1] * 2 + [2] * 8 + [3] * 16, 8: [0, 1, 2, 3, 4, 4, 5, 5] + [6] * 8 + [7] * 16}[kb]  # as in nnue.rs
raw = bytearray(open(net, 'rb').read()); n = 768 * kb * H; half = H // 2
feat = np.frombuffer(raw, '<i2', n).reshape(-1, H); bias = np.frombuffer(raw, '<i2', H, 2 * n); w1 = np.frombuffer(raw, 'i1', H * 128, 2 * (n + H)).reshape(H, 128)
lines = open(fens, encoding='utf-8').read().split('\n'); lines = [l for l in lines[::max(1, len(lines) // 8000)] if l]
act = np.zeros((2 * len(lines), half), bool)
for i, l in enumerate(lines):
    pieces = [(8 * (7 - r) + f, c) for r, row in enumerate(l.split(' ')[0].split('/')) for f, c in enumerate(''.join('.' * int(x) if x.isdigit() else x for x in row)) if c != '.']
    for side in (0, 1):
        king = next(s for s, c in pieces if c == 'Kk'[side]) ^ 56 * side; f = king % 8
        mirror = 7 * (kb > 1 and f > 3); bucket = LAYOUT[king // 8 * 4 + min(f, 7 - f)]
        x = bias + feat[[768 * bucket + ((384 * (c.isupper() == bool(side)) + 64 * 'pnbrqk'.index(c.lower()) + (s ^ 56 * side)) ^ mirror) for s, c in pieces]].sum(0, dtype='i4')
        x = np.clip(x, 0, 255); act[2 * i + side] = x[:half] * x[half:] >= 256
bits = np.packbits(act, 0).T; ones = np.array([bin(x).count('1') for x in range(256)], 'u1')  # one row per neuron, one bit per position
count = lambda b: ones[b].sum(-1, dtype='i8')  # in how many positions a group with these bits must be computed
# first the least active neuron left, with the three that wake it up least
left, groups = list(np.argsort(act.sum(0))), []
while left:
    g = [left.pop(0)]
    for _ in range(3): g.append(left.pop(int(count(bits[left] | np.bitwise_or.reduce(bits[g], 0)).argmin())))
    groups.append(g)
share = lambda gs: sum(count(np.bitwise_or.reduce(bits[g], 0)) for g in gs) / len(act) / len(gs)
before, first = share(np.arange(half).reshape(-1, 4)), share(groups)
# then neurons change places between two groups as long as it helps
better = True
while better:
    better = False
    for a in range(len(groups)):
        for b in range(a):
            x, y = groups[a], groups[b]
            without = lambda g: np.array([np.bitwise_or.reduce(bits[g[:i] + g[i + 1:]], 0) for i in range(4)])
            new = count(without(x)[:, None] | bits[y][None]) + count(without(y)[None] | bits[x][:, None]); i, k = np.unravel_index(new.argmin(), new.shape)
            if new[i, k] < count(np.bitwise_or.reduce(bits[x], 0)) + count(np.bitwise_or.reduce(bits[y], 0)): x[i], y[k] = y[k], x[i]; better = True
order = [n for g in groups for n in g]
print('active products %.1f %%; groups of four to compute: %.1f %% before, %.1f %% grouped, %.1f %% after the exchanges' % (100 * act.mean(), 100 * before, 100 * first, 100 * share(groups)))
both = np.array(order + [i + half for i in order])
new = [feat[:, both].tobytes(), bias[both].tobytes(), w1[both].tobytes()]; raw[:sum(map(len, new))] = b''.join(new); open(out, 'wb').write(raw)
