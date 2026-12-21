"""
Double DQN (dueling network, n-step returns) with action masking and self-play.

    cd AI
    python -m training.train_dqn --steps 300000

Writes models/dqn.pt and models/dqn_log.csv.
"""
from __future__ import annotations

import argparse
import collections
import copy
import csv
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn

from environment.game_env import SnakeLaddersEnv
from environment.game_rules import NUM_ACTIONS, OBS_DIM, heuristic_policy

from .evaluate import win_rate
from .networks import NetPolicy, QNetwork, masked, save_checkpoint
from .self_play import OpponentPool


class Replay:
    def __init__(self, cap: int):
        self.cap, self.i, self.n = cap, 0, 0
        self.s = np.zeros((cap, OBS_DIM), np.float32)
        self.a = np.zeros(cap, np.int64)
        self.r = np.zeros(cap, np.float32)
        self.s2 = np.zeros((cap, OBS_DIM), np.float32)
        self.m2 = np.zeros((cap, NUM_ACTIONS), bool)
        self.d = np.zeros(cap, np.float32)

    def add(self, s, a, r, s2, m2, d):
        j = self.i
        self.s[j], self.a[j], self.r[j], self.s2[j], self.m2[j], self.d[j] = s, a, r, s2, m2, d
        self.i = (self.i + 1) % self.cap
        self.n = min(self.n + 1, self.cap)

    def sample(self, k: int):
        j = np.random.randint(0, self.n, k)
        return (torch.from_numpy(self.s[j]), torch.from_numpy(self.a[j]), torch.from_numpy(self.r[j]),
                torch.from_numpy(self.s2[j]), torch.from_numpy(self.m2[j]), torch.from_numpy(self.d[j]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=300_000)
    p.add_argument("--buffer", type=int, default=100_000)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--shaping", type=float, default=1.0, help="potential-based shaping weight on the position lead")
    p.add_argument("--nstep", type=int, default=3, help="n-step return length")
    p.add_argument("--learn_start", type=int, default=5_000)
    p.add_argument("--train_every", type=int, default=4)
    p.add_argument("--target_every", type=int, default=2_000)
    p.add_argument("--eps_start", type=float, default=1.0)
    p.add_argument("--eps_end", type=float, default=0.05)
    p.add_argument("--eps_frac", type=float, default=0.4, help="fraction of training spent decaying epsilon")
    p.add_argument("--snapshot_every", type=int, default=20_000)
    p.add_argument("--eval_games", type=int, default=400)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--out", default="models")
    a = p.parse_args()

    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.set_num_threads(1)
    os.makedirs(a.out, exist_ok=True)

    q = QNetwork()
    tq = copy.deepcopy(q)
    opt = torch.optim.Adam(q.parameters(), lr=a.lr)
    pool = OpponentPool("dqn", seed=a.seed)
    env = SnakeLaddersEnv(opponent=pool, gamma=a.gamma, shaping=a.shaping, seed=a.seed)
    buf = Replay(a.buffer)

    log = csv.writer(open(os.path.join(a.out, "dqn_log.csv"), "w", newline=""))
    log.writerow(["step", "episodes", "epsilon", "train_win_rate", "win_vs_heuristic", "seconds"])
    s, info = env.reset()
    m = info["action_mask"]
    episodes, results, t0 = 0, [], time.time()
    window: collections.deque = collections.deque()
    eval_every = max(1, a.steps // 10)

    for step in range(1, a.steps + 1):
        eps = max(a.eps_end, a.eps_start - (a.eps_start - a.eps_end) * step / (a.eps_frac * a.steps))
        if random.random() < eps:
            act = int(np.random.choice(np.flatnonzero(m)))
        else:
            with torch.no_grad():
                act = int(torch.argmax(masked(q(torch.from_numpy(s).unsqueeze(0))[0], m)))
        s2, r, term, trunc, info = env.step(act)
        m2 = info["action_mask"]
        # n-step: push (s_t, a_t, r_t + g r_t+1 + ... , s_t+n) once n steps are known
        window.append((s, act, r))
        m_next = m2 if not term else np.ones(NUM_ACTIONS, bool)
        if term:
            while window:
                ret = sum(x[2] * a.gamma ** k for k, x in enumerate(window))
                buf.add(window[0][0], window[0][1], ret, s2, m_next, 1.0)
                window.popleft()
        elif len(window) == a.nstep:
            ret = sum(x[2] * a.gamma ** k for k, x in enumerate(window))
            buf.add(window[0][0], window[0][1], ret, s2, m_next, 0.0)
            window.popleft()
        if term or trunc:
            episodes += 1
            w = env.game.winner
            results.append(1.0 if w == env.me else (0.5 if w == 2 else 0.0))
            s, info = env.reset()
            m = info["action_mask"]
        else:
            s, m = s2, m2

        if step >= a.learn_start and step % a.train_every == 0:
            bs, ba, br, bs2, bm2, bd = buf.sample(a.batch)
            with torch.no_grad():
                # Double DQN: online net picks the action, target net scores it
                a2 = masked(q(bs2), bm2).argmax(1, keepdim=True)
                y = br + a.gamma ** a.nstep * (1 - bd) * tq(bs2).gather(1, a2).squeeze(1)
            qsa = q(bs).gather(1, ba.unsqueeze(1)).squeeze(1)
            loss = nn.functional.smooth_l1_loss(qsa, y)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(q.parameters(), 10.0)
            opt.step()
        if step % a.target_every == 0:
            tq.load_state_dict(q.state_dict())
        if step % a.snapshot_every == 0:
            pool.add_snapshot(q)
        if step % eval_every == 0:
            wr = win_rate(NetPolicy(q, "dqn"), heuristic_policy, a.eval_games, seed=step)["win_rate"]
            q.train()
            tr = float(np.mean(results[-500:])) if results else 0.0
            log.writerow([step, episodes, round(eps, 3), round(tr, 4), round(wr, 4), round(time.time() - t0, 1)])
            print(f"[DQN] step {step}/{a.steps} episodes {episodes} eps {eps:.2f} "
                  f"train-win {tr:.3f} vs-heuristic {wr:.3f} ({time.time() - t0:.0f}s)", flush=True)

    save_checkpoint(os.path.join(a.out, "dqn.pt"), q, "dqn", {"steps": a.steps})
    print("saved", os.path.join(a.out, "dqn.pt"))


if __name__ == "__main__":
    main()
