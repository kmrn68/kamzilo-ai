"""
LUDRIX (ludo, 2 to 4 players): TD(lambda) self-play on the position after a move.

The network sees the table from the side of the player who is about to roll and predicts
each player's chance to win. The four slots are the four corners of the board, counted
from that player, so one network plays with 2, 3 and 4 players.

    cd AI && python -m table_games.ludrix --minutes 15
"""
import argparse, csv, time
import numpy as np
from numba import njit, prange
from .tdnet import init, forward, update, load_bin, save_bin, SPEC

TRACK, END = 40, 43
SLOT = 1 + 4 + 44 + 40 + 40
N_IN, H1, H2, K = SLOT * 4, 128, 32, 4
# prog[slot][piece]: -2 = nobody sits in this corner, -1 yard, 0..39 track, 40..43 home


@njit(**SPEC)
def movable(pr, d, out):
    n, yard = 0, False
    for k in range(4):
        at = pr[k]
        if at < 0:
            if yard or d != 6:
                continue
            to = 0
        else:
            to = at + d
            if to > END:
                continue
        free = True
        for j in range(4):
            if pr[j] == to:
                free = False
        if free:
            out[n] = k; n += 1
            if at < 0:
                yard = True
    return n


@njit(**SPEC)
def move(b, p, k, d):
    to = 0 if b[p, k] < 0 else b[p, k] + d
    b[p, k] = to
    if to < TRACK:
        c = (p * 10 + to) % TRACK
        for q in range(4):
            if q != p:
                for j in range(4):
                    if 0 <= b[q, j] < TRACK and (q * 10 + b[q, j]) % TRACK == c:
                        b[q, j] = -1


@njit(**SPEC)
def finished(pr):
    return min(pr[0], pr[1], pr[2], pr[3]) >= TRACK


@njit(**SPEC)
def encode(b, me, idx, val):
    m = 0
    for s in range(4):
        p = (me + s) % 4
        if b[p, 0] == -2:
            continue
        o = s * SLOT
        idx[m] = o; val[m] = 1; m += 1
        yard = 0
        for k in range(4):
            at = b[p, k]
            if at < 0:
                idx[m] = o + 1 + yard; val[m] = 1; m += 1
                yard += 1
                continue
            idx[m] = o + 5 + at; val[m] = 1; m += 1
            if at < TRACK:
                c, behind, enter = (p * 10 + at) % TRACK, 0, False
                for q in range(4):
                    if q == p or b[q, 0] == -2:
                        continue
                    for j in range(4):
                        x = b[q, j]
                        if x == -1:
                            enter |= c == q * 10
                        elif x >= 0 and x < TRACK:
                            gap = (c - q * 10 - x) % TRACK
                            if 1 <= gap <= 6 and x + gap < TRACK:
                                behind += 1
                if behind:
                    idx[m] = o + 49 + at; val[m] = 1; m += 1
                if behind > 1 or enter:
                    idx[m] = o + 89 + at; val[m] = 1; m += 1
    return m


@njit(**SPEC)
def next_player(b, p):
    p = (p + 1) % 4
    while b[p, 0] == -2:
        p = (p + 1) % 4
    return p


@njit(**SPEC)
def choose(w, b, p, d, opts, n, idx, val, h1, h2, out, t):
    """Best piece for player p after rolling d."""
    if n == 1:
        return opts[0]
    best, bk = -9.0, opts[0]
    for i in range(n):
        t[:] = b
        move(t, p, opts[i], d)
        if finished(t[p]):
            return opts[i]
        q = p if d == 6 else next_player(t, p)
        forward(w, idx, val, encode(t, q, idx, val), h1, h2, out, True)
        s = 0.0
        for j in range(K):
            s += out[j]
        v = out[(p - q) % 4] / s
        if v > best:
            best, bk = v, opts[i]
    return bk


@njit(**SPEC)
def seat(b, n):
    b[:] = -1
    for c in range(4):
        if (n == 2 and c % 2) or c >= n and n != 2:
            b[c] = -2


@njit(**SPEC)
def turn_dice(b, p, tries, opts):
    """Rolls. Returns (die, number of options, same player rolls again)."""
    stuck = True
    for d in range(1, 6):
        if movable(b[p], d, opts):
            stuck = False
    d = np.random.randint(1, 7)
    n = movable(b[p], d, opts)
    return d, n, n == 0 and (d == 6 or (stuck and tries < 2))


@njit(parallel=True, cache=True, fastmath=True)
def train_chunk(w, games, lr, lam, threads):
    errs = np.zeros(threads); plies = np.zeros(threads)
    for th in prange(threads):
        idx = np.zeros(80, np.int64); val = np.zeros(80, np.float32); opts = np.zeros(4, np.int64)
        h1 = np.zeros(H1, np.float32); h2 = np.zeros(H2, np.float32); out = np.zeros(K, np.float32)
        d1 = np.zeros(H1, np.float32); d2 = np.zeros(H2, np.float32); tg = np.zeros(K, np.float32); r = np.zeros(K, np.float32)
        hist = np.zeros((3000, 4, 4), np.int64); who = np.zeros(3000, np.int64); v = np.zeros((3000, K), np.float32)
        b = np.zeros((4, 4), np.int64); t = np.zeros((4, 4), np.int64)
        for g in range(games):
            seat(b, 2 if g % 2 == 0 else 3 + (g // 2) % 2)
            p = 0
            n = tries = 0
            while n < 3000:
                if tries == 0:       # one training position per roll that starts fresh
                    hist[n] = b; who[n] = p
                    forward(w, idx, val, encode(b, p, idx, val), h1, h2, out, True)
                    for j in range(K):
                        v[n, (p + j) % 4] = out[j]
                    n += 1
                d, c, again = turn_dice(b, p, tries, opts)
                if c == 0:
                    if again:
                        tries += 1
                        continue
                    tries = 0; p = next_player(b, p)
                    continue
                k = choose(w, b, p, d, opts, c, idx, val, h1, h2, out, t)
                move(b, p, k, d)
                tries = 0
                if finished(b[p]):
                    break
                if d != 6:
                    p = next_player(b, p)
            tg[:] = 0; tg[p] = 1        # by corner, turned towards the player who rolls below
            for i in range(n - 1, -1, -1):
                for j in range(K):
                    r[j] = tg[(who[i] + j) % 4]
                errs[th] += update(w, idx, val, encode(hist[i], who[i], idx, val), r, lr, h1, h2, out, d2, d1, True)
                for j in range(K):
                    tg[j] = lam * tg[j] + (1 - lam) * v[i, j]
            plies[th] += n
    return errs.sum() / plies.sum(), plies.sum()


@njit(parallel=True, cache=True, fastmath=True)
def duel(wa, wb, games):
    win = np.zeros(games)
    for g in prange(games):
        idx = np.zeros(80, np.int64); val = np.zeros(80, np.float32); opts = np.zeros(4, np.int64)
        h1 = np.zeros(H1, np.float32); h2 = np.zeros(H2, np.float32); out = np.zeros(K, np.float32)
        b = np.zeros((4, 4), np.int64); t = np.zeros((4, 4), np.int64)
        seat(b, 2)
        p = 0
        tries = 0
        while True:
            d, c, again = turn_dice(b, p, tries, opts)
            if c == 0:
                if again:
                    tries += 1
                    continue
                tries = 0; p = 2 - p
                continue
            k = choose(wa if (p == 0) == (g % 2 == 0) else wb, b, p, d, opts, c, idx, val, h1, h2, out, t)
            move(b, p, k, d)
            tries = 0
            if finished(b[p]):
                win[g] = 1 if (p == 0) == (g % 2 == 0) else 0
                break
            if d != 6:
                p = 2 - p
    return win.mean()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--minutes', type=float, default=15)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--lr', type=float, default=0.02)
    p.add_argument('--lam', type=float, default=0.8)
    p.add_argument('--out', default='models/table_games/ludrix')
    p.add_argument('--resume', type=int, default=0, help='games already learned: continue from the saved .bin with a falling learning rate')
    a = p.parse_args()
    import numba; numba.set_num_threads(a.threads)
    w = init(N_IN, H1, H2, K, out_bias=-1.0)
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
        lr = a.lr * (1 if f < 0.4 else 0.3 if f < 0.7 else 0.1 if f < 0.88 else 0.03)
        e, _ = train_chunk(w, 200, np.float32(lr), np.float32(a.lam), a.threads)
        games += 200 * a.threads
        if f >= nxt + (0.5 if a.resume else 0):
            wr = duel(w, old, 6000)
            old = tuple(x.copy() for x in w); nxt += 0.1
            row = [games, round(time.time() - t0), round(float(e), 5), round(wr, 4)]
            log.writerow(row); print('[ludrix]', *row, flush=True)
            save_bin(a.out + '.bin', w)
    save_bin(a.out + '.bin', w)
    print('[ludrix] done', games, 'games')


if __name__ == '__main__':
    main()
