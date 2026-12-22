"""
NARDEX (backgammon): TD(lambda) self-play, the method of TD-Gammon.

The network sees a position from the side that is about to roll and predicts
[win, win a gammon, lose a gammon]. A move is chosen by looking at every legal way to
play the dice and taking the position that is worst for the opponent. After each game
the predictions are pulled towards the ones that came later (lambda-returns).

    cd AI && python -m table_games.nardex --minutes 20
"""
import argparse, csv, time
import numpy as np
from numba import njit, prange
from .tdnet import init, forward, update, load_bin, save_bin, SPEC

BAR, N_IN, H1, H2, K = 24, 202, 160, 32, 3
CAP = 4000
# a position is int8[52]: my 25 points, opponent's 25 points (each from its own side), my off, opponent's off


@njit(**SPEC)
def can_step(s, frm, die):
    if s[frm] <= 0 or (frm != BAR and s[BAR] > 0):
        return False
    to = frm - die
    if to >= 0:
        return s[25 + 23 - to] < 2
    for i in range(6, 25):
        if s[i] > 0:
            return False
    if to == -1:
        return True
    for i in range(frm + 1, 6):
        if s[i] > 0:
            return False
    return True


@njit(**SPEC)
def step(s, frm, die):
    to = frm - die
    s[frm] -= 1
    if to < 0:
        s[50] += 1
        return
    s[to] += 1
    if s[25 + 23 - to] == 1:
        s[25 + 23 - to] = 0
        s[25 + BAR] += 1


@njit(**SPEC)
def expand(buf, a, b, die, lim, last, used):
    """Plays die from every position buf[a:b], appends the new ones after b (without repeats)."""
    n = b
    for q in range(a, b):
        if buf[q, 50] == 15:
            continue
        for frm in range(last[q] if lim else BAR, -1, -1):
            if n >= CAP or not can_step(buf[q], frm, die):
                continue
            buf[n] = buf[q]
            step(buf[n], frm, die)
            dup = False
            for r in range(b, n):
                same = True
                for i in range(51):
                    if buf[r, i] != buf[n, i]:
                        same = False
                        break
                if same:
                    dup = True
                    break
            if not dup:
                last[n] = frm
                n += 1
    return n


@njit(**SPEC)
def plays(s, x, y, buf, last, used):
    """All positions after the dice x, y. Returns the range [a, b) in buf."""
    buf[0] = s
    last[0] = BAR
    if x == y:
        a, b = 0, 1
        for _ in range(4):
            n = expand(buf, a, b, x, True, last, used)
            if n == b:
                break
            a, b = b, n
            if buf[a, 50] == 15:
                break
        return a, b
    big, small = max(x, y), min(x, y)
    e1 = expand(buf, 0, 1, big, False, last, used)         # [1, e1): big die first
    for q in range(1, e1):
        if buf[q, 50] == 15:
            return q, q + 1
    e2 = expand(buf, 1, e1, small, False, last, used)      # [e1, e2): both dice
    # the other order
    t = e2
    buf[t] = s
    f1 = expand(buf, t, t + 1, small, False, last, used)
    for q in range(t + 1, f1):
        if buf[q, 50] == 15:
            return q, q + 1
    f2 = expand(buf, t + 1, f1, big, False, last, used)
    if e2 > e1 or f2 > f1:                                 # both dice can be played
        n = e2
        for q in range(f1, f2):
            buf[n] = buf[q]
            n += 1
        return e1, n
    if e1 > 1:
        return 1, e1
    if f1 > t + 1:
        return t + 1, f1
    return 0, 1


@njit(**SPEC)
def flip(s, t):
    for i in range(25):
        t[i], t[25 + i] = s[25 + i], s[i]
    t[50], t[51] = s[51], s[50]


@njit(**SPEC)
def encode(s, idx, val):
    m = 0
    for side in range(2):
        o, pips = side * 98, 0
        for i in range(24):
            c = s[side * 25 + i]
            pips += c * (i + 1)
            for u in range(3):
                if c > u:
                    idx[m] = o + i * 4 + u; val[m] = 1; m += 1
            if c > 3:
                idx[m] = o + i * 4 + 3; val[m] = (c - 3) * 0.5; m += 1
        c = s[side * 25 + BAR]
        pips += c * 25
        if c:
            idx[m] = o + 96; val[m] = c * 0.5; m += 1
        if s[50 + side]:
            idx[m] = o + 97; val[m] = s[50 + side] / 15; m += 1
        idx[m] = 196 + side; val[m] = pips / 100; m += 1
    # contact: my rearmost checker has not passed the opponent's rearmost one
    a = b = -1
    for i in range(25):
        if s[i]:
            a = i
        if s[25 + i]:
            b = i
    idx[m] = 198 if a + b >= 24 else 199; val[m] = 1; m += 1
    if s[50] == 0:
        idx[m] = 200; val[m] = 1; m += 1
    if s[51] == 0:
        idx[m] = 201; val[m] = 1; m += 1
    return m


@njit(**SPEC)
def equity(o, g):
    return 2 * o[0] - 1 + g * (o[1] - o[2])


@njit(**SPEC)
def best_play(w, s, x, y, g, buf, last, used, idx, val, h1, h2, out, t):
    a, b = plays(s, x, y, buf, last, used)
    best, k = -9.0, a
    for q in range(a, b):
        if buf[q, 50] == 15:
            return q
        flip(buf[q], t)
        forward(w, idx, val, encode(t, idx, val), h1, h2, out, True)
        v = -equity(out, g)
        if v > best:
            best, k = v, q
    return k


@njit(**SPEC)
def start(s):
    s[:] = 0
    for o in (0, 25):
        s[o + 23] = 2; s[o + 12] = 5; s[o + 7] = 3; s[o + 5] = 5


@njit(parallel=True, cache=True, fastmath=True)
def train_chunk(w, games, lr, lam, g, threads):
    errs = np.zeros(threads); plies = np.zeros(threads)
    for th in prange(threads):
        buf = np.zeros((CAP + 1, 52), np.int8); last = np.zeros(CAP + 1, np.int64); used = last
        idx = np.zeros(80, np.int64); val = np.zeros(80, np.float32)
        h1 = np.zeros(H1, np.float32); h2 = np.zeros(H2, np.float32); out = np.zeros(K, np.float32)
        d1 = np.zeros(H1, np.float32); d2 = np.zeros(H2, np.float32); tg = np.zeros(K, np.float32)
        hist = np.zeros((2000, 52), np.int8); v = np.zeros((2001, K), np.float32)
        s = np.zeros(52, np.int8); t = np.zeros(52, np.int8)
        for _ in range(games):
            start(s)
            n = 0
            x, y = np.random.randint(1, 7), np.random.randint(1, 7)
            while x == y:
                x, y = np.random.randint(1, 7), np.random.randint(1, 7)
            while True:
                hist[n] = s
                forward(w, idx, val, encode(s, idx, val), h1, h2, out, True)
                v[n] = out
                n += 1
                q = best_play(w, s, x, y, g, buf, last, used, idx, val, h1, h2, out, t)
                if buf[q, 50] == 15 or n == 2000:
                    # result seen by the winner, who made the last move
                    tg[0] = 1; tg[1] = 1 if buf[q, 51] == 0 else 0; tg[2] = 0
                    break
                flip(buf[q], s)
                x, y = np.random.randint(1, 7), np.random.randint(1, 7)
            for i in range(n - 1, -1, -1):
                errs[th] += update(w, idx, val, encode(hist[i], idx, val), tg, lr, h1, h2, out, d2, d1, True)
                # lambda-return, seen by the other side one move earlier
                r0 = lam * tg[0] + (1 - lam) * v[i, 0]; r1 = lam * tg[1] + (1 - lam) * v[i, 1]; r2 = lam * tg[2] + (1 - lam) * v[i, 2]
                tg[0] = 1 - r0; tg[1] = r2; tg[2] = r1
            plies[th] += n
    return errs.sum() / plies.sum(), plies.sum()


@njit(parallel=True, cache=True, fastmath=True)
def duel(wa, wb, games, g):
    """Network a against network b: (win rate, points per game)."""
    win = np.zeros(games); pts = np.zeros(games)
    for k in prange(games):
        buf = np.zeros((CAP + 1, 52), np.int8); last = np.zeros(CAP + 1, np.int64)
        idx = np.zeros(80, np.int64); val = np.zeros(80, np.float32)
        h1 = np.zeros(H1, np.float32); h2 = np.zeros(H2, np.float32); out = np.zeros(K, np.float32)
        s = np.zeros(52, np.int8); t = np.zeros(52, np.int8)
        start(s)
        me = k % 2
        while True:
            x, y = np.random.randint(1, 7), np.random.randint(1, 7)
            q = best_play(wa if me == 0 else wb, s, x, y, g, buf, last, last, idx, val, h1, h2, out, t)
            if buf[q, 50] == 15:
                p = 2 if buf[q, 51] == 0 else 1
                win[k] = 1 if me == 0 else 0
                pts[k] = p if me == 0 else -p
                break
            flip(buf[q], s)
            me = 1 - me
    return win.mean(), pts.mean()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--minutes', type=float, default=20)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--lr', type=float, default=0.02)
    p.add_argument('--lam', type=float, default=0.7)
    p.add_argument('--gammon', type=float, default=0.5, help='worth of a gammon next to a win while learning')
    p.add_argument('--out', default='models/table_games/nardex')
    p.add_argument('--resume', type=int, default=0, help='games already learned: continue from the saved .bin with a falling learning rate')
    a = p.parse_args()
    import numba; numba.set_num_threads(a.threads)
    w = init(N_IN, H1, H2, K)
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
        e, _ = train_chunk(w, 250, np.float32(lr), np.float32(a.lam), a.gammon, a.threads)
        games += 250 * a.threads
        if f >= nxt + (0.5 if a.resume else 0):
            wr, _ = duel(w, old, 4000, a.gammon)
            old = tuple(x.copy() for x in w); nxt += 0.1
            row = [games, round(time.time() - t0), round(float(e), 5), round(wr, 4)]
            log.writerow(row); print('[nardex]', *row, flush=True)
            save_bin(a.out + '.bin', w)
    save_bin(a.out + '.bin', w)
    print('[nardex] done', games, 'games')


if __name__ == '__main__':
    main()
