"""
TICRIX (9x9, four in a row): AlphaZero-style self-play.

A small convolutional network looks at the board and gives (1) how promising every cell
is and (2) who is winning. A Monte Carlo tree search uses both to pick moves, the search
plays against itself, and the network learns to predict the search's choice and the
final result. Forced moves (win now, block now, make two threats at once) are found by
rule, so the network only has to learn what lies deeper.

    cd AI && python -m table_games.ticrix --minutes 45
"""
import argparse, csv, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from numba import njit, prange

N, C = 9, 81
PLANES, CH = 8, 32
LINES = np.array([[(r + dr * i) * N + c + dc * i for i in range(4)] for r in range(N) for c in range(N)
                  for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)) if r + 3 * dr < N and 0 <= c + 3 * dc < N])
OPT = dict(cache=True, nogil=True)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(PLANES, CH, 3, padding=1)
        self.c2 = nn.Conv2d(CH, CH, 3, padding=1)
        self.c3 = nn.Conv2d(CH, CH, 3, padding=1)
        self.p = nn.Conv2d(CH, 1, 1)
        self.v1 = nn.Conv2d(CH, 2, 1)
        self.v2 = nn.Linear(2 * C, 32)
        self.v3 = nn.Linear(32, 1)

    def forward(self, x):
        a = F.relu(self.c1(x))
        b = F.relu(self.c2(a)) + a
        h = F.relu(self.c3(b)) + b
        v = F.relu(self.v2(F.relu(self.v1(h)).flatten(1)))
        return self.p(h).flatten(1), torch.tanh(self.v3(v)).squeeze(1)


def save_bin(path, net):
    np.concatenate([p.detach().numpy().ravel() for p in net.parameters()]).astype('<f4').tofile(path)


@njit(**OPT)
def look(b, me, x):
    """Fills the 8 input planes x[8, 81] for the side to move and finds forced moves.
    Returns (kind, cell): 1 = cell wins by force, -1 = lost, 2 = cell is the only move, 0 = open."""
    x[:] = 0
    first = np.full((2, C), -1)
    for i in range(C):
        if b[i] >= 0:
            x[0 if b[i] == me else 1, i] = 1
        x[7, i] = 1
    win = -1; block = -1; blocks = 0
    for l in range(LINES.shape[0]):
        mine = his = 0
        for t in range(4):
            v = b[LINES[l, t]]
            if v == me: mine += 1
            elif v >= 0: his += 1
        if mine and his or mine + his < 2:
            continue
        side = 0 if mine else 1
        k = mine + his
        if k == 3:
            for t in range(4):
                c = LINES[l, t]
                if b[c] < 0:
                    if side == 0: win = c
                    elif x[2, c] == 0:
                        x[2, c] = 1; blocks += 1; block = c
        elif k == 2:
            c = d = -1
            for t in range(4):
                if b[LINES[l, t]] < 0:
                    if c < 0: c = LINES[l, t]
                    else: d = LINES[l, t]
            for u, w in ((c, d), (d, c)):   # a stone on u threatens to win on w
                if first[side, u] < 0:
                    first[side, u] = w; x[3 + side * 2, u] = 1
                elif first[side, u] != w:
                    x[4 + side * 2, u] = 1
    if win >= 0: return 1, win
    if blocks > 1: return -1, block
    if blocks == 1: return 2, block
    for i in range(C):
        if x[4, i] > 0: return 1, i
    return 0, -1


@njit(**OPT)
def select(b, me, Nn, W, P, kid, kind, val, path, cpuct):
    """Walks down the tree from node 0. Returns (path length, node, side to move); b is left at the leaf."""
    node, n = 0, 0
    while True:
        tot = 0.0; wsum = 0.0; seen = 0.0
        for c in range(C):
            tot += Nn[node, c]
            if Nn[node, c] > 0: seen += P[node, c]; wsum += W[node, c]
        base = (val[node] + wsum) / (1 + tot) - 0.25 * np.sqrt(seen)
        s = cpuct * np.sqrt(tot + 1)
        best, bc = -1e9, -1
        for c in range(C):
            if P[node, c] < 0: continue
            q = W[node, c] / Nn[node, c] if Nn[node, c] > 0 else base
            u = q + s * P[node, c] / (1 + Nn[node, c])
            if u > best: best, bc = u, c
        path[n, 0] = node; path[n, 1] = bc; n += 1
        b[bc] = me; me = 1 - me
        k = kid[node, bc]
        if k < 0: return n, -1, me
        if kind[k] != 0: return n, k, me
        node = k


@njit(**OPT)
def backup(Nn, W, path, n, v):
    """v = value for the side to move at the leaf."""
    for i in range(n - 1, -1, -1):
        v = -v
        Nn[path[i, 0], path[i, 1]] += 1
        W[path[i, 0], path[i, 1]] += v


@njit(**OPT)
def set_node(P, val, kind, node, b, logits, v, only):
    """Stores the network's opinion; -1 marks cells that may not be played."""
    kind[node] = 0; val[node] = v
    m = -1e9
    for c in range(C):
        if b[c] < 0 and (only < 0 or c == only): m = max(m, logits[c])
    s = 0.0
    for c in range(C):
        if b[c] < 0 and (only < 0 or c == only):
            P[node, c] = np.exp(logits[c] - m); s += P[node, c]
        else: P[node, c] = -1
    for c in range(C):
        if P[node, c] >= 0: P[node, c] /= s


@njit(parallel=True, cache=True)
def leaves(boards, side, on, Nn, W, P, kid, kind, val, size, path, plen, lb, lme, x, only, cpuct):
    """One descent in every game. need[g] = 1 when the network has to judge the new leaf x[g]."""
    G = boards.shape[0]; need = np.zeros(G, np.bool_)
    for g in prange(G):
        if not on[g]: continue
        b = lb[g]; b[:] = boards[g]
        n, k, me = select(b, side[g], Nn[g], W[g], P[g], kid[g], kind[g], val[g], path[g], cpuct)
        plen[g] = n; lme[g] = me
        if k >= 0:
            backup(Nn[g], W[g], path[g], n, val[g, k]); continue
        full = True
        for c in range(C):
            if b[c] < 0: full = False
        k = size[g]; size[g] += 1
        kid[g, path[g, n - 1, 0], path[g, n - 1, 1]] = k
        if full: t, c = 3, -1
        else: t, c = look(b, me, x[g])
        if t in (1, -1, 3):
            kind[g, k] = 1; val[g, k] = 0 if t == 3 else t
            backup(Nn[g], W[g], path[g], n, val[g, k])
        else:
            need[g] = True; only[g] = c if t == 2 else -1
    return need


@njit(parallel=True, cache=True)
def grow(need, Nn, W, P, kind, val, size, path, plen, lb, only, logits, v):
    for g in prange(need.size):
        if need[g]:
            set_node(P[g], val[g], kind[g], size[g] - 1, lb[g], logits[g], v[g], only[g])
            backup(Nn[g], W[g], path[g], plen[g], v[g])


class Search:
    """Tree search in many games at once, so the network can judge the positions in batches."""
    def __init__(self, G, sims):
        cap = sims + 2
        self.G, self.sims = G, sims
        self.Nn = np.zeros((G, cap, C), np.float32); self.W = np.zeros((G, cap, C), np.float32); self.P = np.zeros((G, cap, C), np.float32)
        self.kid = np.zeros((G, cap, C), np.int16); self.kind = np.zeros((G, cap), np.int8); self.val = np.zeros((G, cap), np.float32)
        self.size = np.zeros(G, np.int64); self.path = np.zeros((G, C + 1, 2), np.int64); self.plen = np.zeros(G, np.int64)
        self.lb = np.zeros((G, C), np.int8); self.lme = np.zeros(G, np.int64); self.x = np.zeros((G, PLANES, C), np.float32); self.only = np.zeros(G, np.int64)

    def ask(self, net, x):
        with torch.inference_mode():
            p, v = net(torch.from_numpy(x).view(-1, PLANES, N, N))
        return p.numpy().astype(np.float32), v.numpy().astype(np.float32)

    def run(self, net, boards, side, on, noise, rng, cpuct=1.6):
        """Visit counts of the root moves; `on` marks open positions (no forced move)."""
        self.Nn[:] = 0; self.W[:] = 0; self.kid[:] = -1; self.kind[:] = 0; self.size[:] = 1
        x = np.zeros((self.G, PLANES, C), np.float32)
        for g in np.flatnonzero(on): look(boards[g], side[g], x[g])
        p, v = self.ask(net, x)
        for g in np.flatnonzero(on):
            set_node(self.P[g], self.val[g], self.kind[g], 0, boards[g], p[g], v[g], -1)
            if noise:
                ok = self.P[g, 0] >= 0
                self.P[g, 0, ok] = 0.75 * self.P[g, 0, ok] + 0.25 * rng.dirichlet(np.full(ok.sum(), 0.15))
        lo = np.zeros((self.G, C), np.float32); vv = np.zeros(self.G, np.float32)
        for _ in range(self.sims):
            need = leaves(boards, side, on, self.Nn, self.W, self.P, self.kid, self.kind, self.val, self.size, self.path, self.plen, self.lb, self.lme, self.x, self.only, cpuct)
            i = np.flatnonzero(need)
            if len(i):
                lo[i], vv[i] = self.ask(net, self.x[i])
                grow(need, self.Nn, self.W, self.P, self.kind, self.val, self.size, self.path, self.plen, self.lb, self.only, lo, vv)
        return self.Nn[:, 0], self.W[:, 0].sum(1) / np.maximum(1, self.Nn[:, 0].sum(1))


def duel(net_a, net_b, games, sims, seed=5):
    """Pairs of games from the same random opening with seats swapped. Score of a."""
    rng = np.random.default_rng(seed)
    b = np.full((games, C), -1, np.int8); side = np.zeros(games, np.int64); res = np.full(games, np.nan)
    for g in range(0, games, 2):
        for t, c in enumerate(rng.choice(C, 3, replace=False)): b[g, c] = b[g + 1, c] = t % 2
        side[g] = side[g + 1] = 1
    a_is = np.arange(games) % 2
    S = Search(games, sims); x = np.zeros((PLANES, C), np.float32)
    while np.isnan(res).any():
        on = np.isnan(res); mv = np.full(games, -1)
        for g in np.flatnonzero(on):
            if (b[g] >= 0).all(): res[g] = 0.5; on[g] = False; continue
            k, c = look(b[g], side[g], x)
            if k in (1, -1): res[g] = float((side[g] == a_is[g]) == (k == 1)); on[g] = False
            elif k == 2: mv[g] = c; on[g] = False
        for who, net in ((0, net_a), (1, net_b)):
            o = on & ((side == a_is) == (who == 0))
            if o.any():
                n, _ = S.run(net, b, side, o, False, rng)
                mv[o] = n[o].argmax(1)
        for g in np.flatnonzero(mv >= 0): b[g, mv[g]] = side[g]; side[g] ^= 1
    return res.mean()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--minutes', type=float, default=45)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--games', type=int, default=384, help='games played at the same time')
    p.add_argument('--sims', type=int, default=64)
    p.add_argument('--out', default='models/table_games/ticrix')
    a = p.parse_args()
    import numba, copy; numba.set_num_threads(a.threads); torch.set_num_threads(a.threads)
    torch.manual_seed(1); rng = np.random.default_rng(1)
    net = Net(); opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
    CAP = 200_000
    X = np.zeros((CAP, PLANES, N, N), np.float32); Pi = np.zeros((CAP, N, N), np.float32); Z = np.zeros(CAP, np.float32)
    filled = pos = 0
    G = a.games; S = Search(G, a.sims)
    b = np.full((G, C), -1, np.int8); side = np.zeros(G, np.int64); ply = np.zeros(G, np.int64); warm = np.zeros(G, np.int64)
    hist = [[] for _ in range(G)]
    def deal(g):
        b[g] = -1; side[g] = 0; ply[g] = 0; hist[g] = []; warm[g] = rng.choice([1, 1, 2, 3, 4, 5])
    for g in range(G): deal(g)
    log = csv.writer(open(a.out + '_log.csv', 'w', newline='')); log.writerow(['games', 'seconds', 'policy_loss', 'value_loss', 'win_vs_previous'])
    t0, games, old, nxt, x = time.time(), 0, copy.deepcopy(net), 0.1, np.zeros((PLANES, C), np.float32)
    lp = lv = 0.0
    while True:
        f = (time.time() - t0) / 60 / a.minutes
        if f >= 1: break
        for q in opt.param_groups: q['lr'] = 2e-3 if f < 0.5 else 7e-4 if f < 0.8 else 2e-4
        mv = np.full(G, -1); on = np.ones(G, bool); fresh = 0
        for g in range(G):
            res = None
            if (b[g] >= 0).all(): res = 0
            elif ply[g] < warm[g]:
                on[g] = False
                near = np.flatnonzero(b[g] < 0)
                mv[g] = rng.choice(near); continue
            else:
                k, c = look(b[g], side[g], x)
                if k in (1, -1): res = k
                elif k == 2: mv[g] = c; on[g] = False; continue
            if res is not None:          # decided: every stored position of this game learns the result
                for (hx, hp, hs, hq) in hist[g]:
                    z = res if hs == side[g] else -res
                    X[pos], Pi[pos], Z[pos] = hx, hp, 0.75 * z + 0.25 * hq
                    pos = (pos + 1) % CAP; filled = min(CAP, filled + 1); fresh += 1
                games += 1; deal(g); on[g] = False
                mv[g] = rng.integers(C)
        if on.any():
            n, q = S.run(net, b, side, on, True, rng)
            for g in np.flatnonzero(on):
                pi = n[g] / n[g].sum()
                look(b[g], side[g], x)
                hist[g].append((x.reshape(PLANES, N, N).copy(), pi.reshape(N, N).copy(), side[g], q[g]))
                mv[g] = rng.choice(C, p=pi / pi.sum()) if ply[g] < warm[g] + 4 else n[g].argmax()
        for g in range(G): b[g, mv[g]] = side[g]; side[g] ^= 1; ply[g] += 1
        if filled < 5000: continue
        for _ in range(max(1, round(fresh * 6 / 512))):   # every position is used about six times
            i = rng.integers(filled, size=512); k = int(rng.integers(8))
            xb, pb = X[i], Pi[i]
            if k & 1: xb, pb = xb[:, :, ::-1], pb[:, ::-1]
            if k & 2: xb, pb = xb[..., ::-1], pb[..., ::-1]
            if k & 4: xb, pb = xb.transpose(0, 1, 3, 2), pb.transpose(0, 2, 1)
            lo, v = net(torch.from_numpy(xb.copy()))
            occupied = torch.from_numpy((xb[:, 0] + xb[:, 1]).reshape(-1, C).copy()) > 0
            l1 = -(torch.from_numpy(pb.reshape(-1, C).copy()) * F.log_softmax(lo.masked_fill(occupied, -30), 1)).sum(1).mean()
            l2 = F.mse_loss(v, torch.from_numpy(Z[i]))
            opt.zero_grad(); (l1 + l2).backward(); opt.step()
            lp += 0.02 * (l1.item() - lp); lv += 0.02 * (l2.item() - lv)
        if f >= nxt:
            wr = duel(net, old, 200, a.sims); old = copy.deepcopy(net); nxt += 0.1
            row = [games, round(time.time() - t0), round(lp, 4), round(lv, 4), round(float(wr), 4)]
            log.writerow(row); print('[ticrix]', *row, flush=True); save_bin(a.out + '.bin', net)
    save_bin(a.out + '.bin', net); torch.save(net.state_dict(), a.out + '.pt')
    print('[ticrix] done', games, 'games')


if __name__ == '__main__':
    main()
