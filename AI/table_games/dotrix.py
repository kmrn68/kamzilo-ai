"""
DOTRIX (dots and boxes, 5x5 boxes, 2 to 4 players): deep Q-learning with self-play.

The network predicts how many of the boxes that are still open each player will get,
counted from the player to move. The value of a line is "boxes it closes + the value of
the position after it", and the best line of the next position is the learning target
(Q-learning; Watkins' Q(lambda) carries results back faster, and is cut at random moves).
Every position is learned in one of its 8 mirrored or turned forms.

    cd AI && python -m table_games.dotrix --minutes 25
"""
import argparse, csv, time
import numpy as np
from numba import njit, prange
from .tdnet import init, forward, update, load_bin, save_bin, SPEC

S, EDGES, BOXES = 5, 60, 25
H = (S + 1) * S
N_IN, H1, H2, K = 60 + 50 + 3 + 2 + 8 + 18, 192, 48, 4
SCALE = 0.2     # the network works in units of five boxes

BOX_EDGES = np.array([[r * S + c, (r + 1) * S + c, H + r * (S + 1) + c, H + r * (S + 1) + c + 1] for r in range(S) for c in range(S)])
EDGE_BOXES = np.full((EDGES, 2), -1)
for _b, _es in enumerate(BOX_EDGES):
    for _e in _es:
        EDGE_BOXES[_e, 0 if EDGE_BOXES[_e, 0] < 0 else 1] = _b


def _symmetries():
    out = []
    for k in range(8):
        def f(y, x):
            if k & 4:
                y, x = x, y
            return (S - y if k & 1 else y), (S - x if k & 2 else x)
        perm = []
        for e in range(EDGES):
            a, b = ((e // S, e % S), (e // S, e % S + 1)) if e < H else (((e - H) // (S + 1), (e - H) % (S + 1)), ((e - H) // (S + 1) + 1, (e - H) % (S + 1)))
            (y, x), (y2, x2) = sorted([f(*a), f(*b)])
            perm.append(y * S + x if y == y2 else H + y * (S + 1) + x)
        out.append(perm)
    return np.array(out)


SYM = _symmetries()


@njit(**SPEC)
def closes(e, sides, x):
    """Boxes that drawing line x would finish."""
    n = 0
    for t in range(2):
        b = EDGE_BOXES[x, t]
        if b >= 0 and sides[b] == 3:
            n += 1
    return n


@njit(**SPEC)
def draw(e, sides, x, v):
    e[x] = 1 if v > 0 else 0
    for t in range(2):
        b = EDGE_BOXES[x, t]
        if b >= 0:
            sides[b] += v


@njit(**SPEC)
def encode(e, sides, n, idx, val, stack, seen):
    m = left = safe = 0
    for x in range(EDGES):
        if e[x]:
            idx[m] = x; m += 1
        else:
            left += 1
            a, b = EDGE_BOXES[x]
            if sides[a] < 2 and (b < 0 or sides[b] < 2):
                safe += 1
    size0 = size1 = size2 = 0
    for b in range(BOXES):
        seen[b] = 0
        if sides[b] == 2 or sides[b] == 3:
            idx[m] = 60 + (sides[b] - 2) * 25 + b; m += 1
    # chains: boxes with two or three sides that share an open line
    for b in range(BOXES):
        if seen[b] or sides[b] < 2 or sides[b] > 3:
            continue
        top, size = 1, 0
        stack[0] = b; seen[b] = 1
        while top:
            top -= 1
            c = stack[top]; size += 1
            for t in range(4):
                x = BOX_EDGES[c, t]
                if e[x]:
                    continue
                o = EDGE_BOXES[x, 0] + EDGE_BOXES[x, 1] - c
                if EDGE_BOXES[x, 1] >= 0 and not seen[o] and 2 <= sides[o] <= 3:
                    seen[o] = 1; stack[top] = o; top += 1
        if size == 1:
            size0 += 1
        elif size == 2:
            size1 += 1
        else:
            size2 += 1
    idx[m] = 110 + n - 2; m += 1
    idx[m] = 113 + safe % 2; m += 1
    idx[m] = 115 + min(safe, 7); m += 1
    idx[m] = 123 + min(size0, 5); m += 1
    idx[m] = 129 + min(size1, 5); m += 1
    idx[m] = 135 + min(size2, 5); m += 1
    for t in range(m):
        val[t] = 1
    return m


@njit(**SPEC)
def best_line(w, e, sides, n, left, idx, val, h1, h2, out, stack, seen, vec):
    """Greedy line, and in vec the boxes everyone is expected to get (from the mover)."""
    best, k = -99.0, -1
    off = np.random.randint(EDGES)
    for y in range(EDGES):
        x = (y + off) % EDGES
        if e[x]:
            continue
        got = closes(e, sides, x)
        if left == 1:
            out[:] = 0
        else:
            draw(e, sides, x, 1)
            forward(w, idx, val, encode(e, sides, n, idx, val, stack, seen), h1, h2, out, False)
            draw(e, sides, x, -1)
        # everything still open goes to somebody: spread the difference evenly
        rest = -got * 1.0
        for b in range(BOXES):
            if sides[b] < 4:
                rest += 1
        for j in range(n):
            rest -= out[j] / SCALE
        for j in range(n):
            out[j] += rest / n * SCALE
        turn = 0 if got else 1
        me = out[(n - turn) % n] / SCALE + got
        others = 0.0
        for j in range(1, n):
            others += out[(j - turn) % n] / SCALE
        v = me - others / (n - 1)
        if v > best:
            best, k = v, x
            for j in range(n):
                vec[j] = out[(j - turn) % n] / SCALE + (got if j == 0 else 0)
    return k


@njit(parallel=True, cache=True, fastmath=True)
def train_chunk(w, games, lr, lam, eps, threads):
    errs = np.zeros(threads); plies = np.zeros(threads)
    for th in prange(threads):
        idx = np.zeros(140, np.int64); val = np.zeros(140, np.float32)
        stack = np.zeros(30, np.int64); seen = np.zeros(30, np.int64)
        h1 = np.zeros(H1, np.float32); h2 = np.zeros(H2, np.float32); out = np.zeros(K, np.float32)
        d1 = np.zeros(H1, np.float32); d2 = np.zeros(H2, np.float32); tg = np.zeros(K, np.float32)
        e = np.zeros(EDGES, np.int64); sides = np.zeros(BOXES, np.int64)
        line = np.zeros(EDGES, np.int64); who = np.zeros(EDGES + 1, np.int64); got = np.zeros(EDGES, np.int64); greedy = np.zeros(EDGES, np.int64)
        back = np.zeros((EDGES, 4), np.float32); vec = np.zeros(4, np.float32); ret = np.zeros(4, np.float32)
        for g in range(games):
            n = 2 if g % 5 < 3 else g % 5
            e[:] = 0; sides[:] = 0
            p = 0
            warm = np.random.randint(0, 25)
            for i in range(EDGES):
                k = best_line(w, e, sides, n, EDGES - i, idx, val, h1, h2, out, stack, seen, vec)
                for j in range(n):
                    back[i, (p + j) % n] = vec[j]
                x = k
                if i < warm or np.random.random() < eps:
                    x = np.random.randint(EDGES)
                    while e[x]:
                        x = (x + 1) % EDGES
                line[i] = x; who[i] = p; greedy[i] = x == k; got[i] = closes(e, sides, x)
                draw(e, sides, x, 1)
                if not got[i]:
                    p = (p + 1) % n
            # backwards: ret[q] = boxes player q still gets from here on
            ret[:] = 0
            sym = SYM[np.random.randint(8)]
            for i in range(EDGES - 1, -1, -1):
                if greedy[i]:
                    ret[who[i]] += got[i]
                    # the boxes predicted by the best line now, mixed with what really followed
                    for q in range(n):
                        ret[q] = lam * ret[q] + (1 - lam) * back[i, q]
                else:
                    for q in range(n):
                        ret[q] = back[i, q]
                # position i, turned by a random symmetry
                e[:] = 0; sides[:] = 0
                for t in range(i):
                    draw(e, sides, sym[line[t]], 1)
                m = encode(e, sides, n, idx, val, stack, seen)
                tg[:] = 0
                for j in range(n):
                    tg[j] = ret[(who[i] + j) % n] * SCALE
                errs[th] += update(w, idx, val, m, tg, lr, h1, h2, out, d2, d1, False)
            plies[th] += EDGES
    return errs.sum() / plies.sum(), plies.sum()


@njit(parallel=True, cache=True, fastmath=True)
def duel(wa, wb, games):
    win = np.zeros(games)
    for g in prange(games):
        idx = np.zeros(140, np.int64); val = np.zeros(140, np.float32)
        stack = np.zeros(30, np.int64); seen = np.zeros(30, np.int64)
        h1 = np.zeros(H1, np.float32); h2 = np.zeros(H2, np.float32); out = np.zeros(K, np.float32); vec = np.zeros(4, np.float32)
        e = np.zeros(EDGES, np.int64); sides = np.zeros(BOXES, np.int64)
        p, score = g % 2, 0
        for i in range(EDGES):
            if i < 6:
                x = np.random.randint(EDGES)
                while e[x]:
                    x = (x + 1) % EDGES
            else:
                x = best_line(wa if p == 0 else wb, e, sides, 2, EDGES - i, idx, val, h1, h2, out, stack, seen, vec)
            c = closes(e, sides, x)
            draw(e, sides, x, 1)
            if c:
                score += c if p == 0 else 0
            else:
                p = 1 - p
        win[g] = 1 if score > 12 else 0
    return win.mean()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--minutes', type=float, default=25)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--lr', type=float, default=0.01)
    p.add_argument('--lam', type=float, default=0.7)
    p.add_argument('--eps', type=float, default=0.03)
    p.add_argument('--out', default='models/table_games/dotrix')
    p.add_argument('--resume', type=int, default=0, help='games already learned: continue from the saved .bin with a falling learning rate')
    a = p.parse_args()
    import numba; numba.set_num_threads(a.threads)
    w = init(N_IN, H1, H2, K, out_bias=0.8)
    if a.resume:
        w = load_bin(a.out + '.bin', N_IN, H1, H2, K)
    log = csv.writer(open(a.out + '_log.csv', 'a' if a.resume else 'w', newline=''))
    if not a.resume:
        log.writerow(['games', 'seconds', 'error', 'win_vs_previous'])
    t0, games, old, nxt = time.time(), a.resume, tuple(x.copy() for x in w), 0.05
    while True:
        f = (time.time() - t0) / 60 / a.minutes
        if f >= 1:
            break
        if a.resume:
            f = 0.5 + f / 2
        lr = a.lr * (1 if f < 0.45 else 0.3 if f < 0.75 else 0.1 if f < 0.9 else 0.03)
        e, _ = train_chunk(w, 50, np.float32(lr), np.float32(a.lam), a.eps, a.threads)
        games += 50 * a.threads
        if f >= nxt + (0.5 if a.resume else 0):
            wr = duel(w, old, 1000)
            old = tuple(x.copy() for x in w); nxt += 0.1
            row = [games, round(time.time() - t0), round(float(e), 5), round(wr, 4)]
            log.writerow(row); print('[dotrix]', *row, flush=True)
            save_bin(a.out + '.bin', w)
    save_bin(a.out + '.bin', w)
    print('[dotrix] done', games, 'games')


if __name__ == '__main__':
    main()
