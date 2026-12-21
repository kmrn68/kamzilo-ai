"""
PPO with action masking and self-play.

    cd AI
    python -m training.train_ppo --steps 300000

Writes models/ppo.pt (checkpoint) and models/ppo_log.csv (training curve).
"""
from __future__ import annotations

import argparse
import csv
import os
import time

import numpy as np
import torch
import torch.nn as nn

from environment.game_env import SnakeLaddersEnv
from environment.game_rules import heuristic_policy

from .evaluate import win_rate
from .networks import ActorCritic, NetPolicy, masked, save_checkpoint
from .self_play import OpponentPool


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=300_000)
    p.add_argument("--envs", type=int, default=16)
    p.add_argument("--rollout", type=int, default=128, help="steps per env per update")
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--minibatch", type=int, default=512)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--shaping", type=float, default=1.0, help="potential-based shaping weight on the position lead")
    p.add_argument("--lam", type=float, default=0.9)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--ent", type=float, default=0.01)
    p.add_argument("--vf", type=float, default=0.5)
    p.add_argument("--snapshot_every", type=int, default=10, help="updates between self-play snapshots")
    p.add_argument("--eval_games", type=int, default=400)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--out", default="models")
    a = p.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    torch.set_num_threads(1)
    os.makedirs(a.out, exist_ok=True)

    net = ActorCritic()
    opt = torch.optim.Adam(net.parameters(), lr=a.lr, eps=1e-5)
    pools = [OpponentPool("ppo", seed=a.seed * 100 + i) for i in range(a.envs)]
    envs = [SnakeLaddersEnv(opponent=pools[i], gamma=a.gamma, shaping=a.shaping, seed=a.seed * 1000 + i) for i in range(a.envs)]

    obs = np.zeros((a.envs, envs[0].observation_space.shape[0]), np.float32)
    masks = np.zeros((a.envs, 10), bool)
    for i, e in enumerate(envs):
        o, info = e.reset()
        obs[i], masks[i] = o, info["action_mask"]

    n_updates = max(1, a.steps // (a.envs * a.rollout))
    log_path = os.path.join(a.out, "ppo_log.csv")
    log = csv.writer(open(log_path, "w", newline=""))
    log.writerow(["update", "steps", "episodes", "train_win_rate", "win_vs_heuristic", "seconds"])
    total_steps, episodes, t0 = 0, 0, time.time()
    recent_results: list[float] = []

    for upd in range(1, n_updates + 1):
        T, N = a.rollout, a.envs
        b_obs = np.zeros((T, N, obs.shape[1]), np.float32)
        b_mask = np.zeros((T, N, 10), bool)
        b_act = np.zeros((T, N), np.int64)
        b_logp = np.zeros((T, N), np.float32)
        b_val = np.zeros((T + 1, N), np.float32)
        b_rew = np.zeros((T, N), np.float32)
        b_done = np.zeros((T, N), np.float32)

        for t in range(T):
            with torch.no_grad():
                logits, v = net(torch.from_numpy(obs))
                dist = torch.distributions.Categorical(logits=masked(logits, masks))
                act = dist.sample()
                logp = dist.log_prob(act)
            b_obs[t], b_mask[t], b_act[t] = obs, masks, act.numpy()
            b_logp[t], b_val[t] = logp.numpy(), v.squeeze(-1).numpy()
            for i, e in enumerate(envs):
                o, r, term, trunc, info = e.step(int(act[i]))
                b_rew[t, i] = r
                if term or trunc:
                    b_done[t, i] = 1.0
                    episodes += 1
                    w = e.game.winner
                    recent_results.append(1.0 if w == e.me else (0.5 if w == 2 else 0.0))
                    o, info = e.reset()
                obs[i], masks[i] = o, info["action_mask"]
            total_steps += N
        with torch.no_grad():
            b_val[T] = net(torch.from_numpy(obs))[1].squeeze(-1).numpy()

        # GAE
        adv = np.zeros((T, N), np.float32)
        last = np.zeros(N, np.float32)
        for t in reversed(range(T)):
            nonterm = 1.0 - b_done[t]
            delta = b_rew[t] + a.gamma * b_val[t + 1] * nonterm - b_val[t]
            last = delta + a.gamma * a.lam * nonterm * last
            adv[t] = last
        ret = adv + b_val[:T]

        f_obs = torch.from_numpy(b_obs.reshape(T * N, -1))
        f_mask = torch.from_numpy(b_mask.reshape(T * N, -1))
        f_act = torch.from_numpy(b_act.reshape(-1))
        f_logp = torch.from_numpy(b_logp.reshape(-1))
        f_adv = torch.from_numpy(adv.reshape(-1))
        f_ret = torch.from_numpy(ret.reshape(-1))

        idx = np.arange(T * N)
        for _ in range(a.epochs):
            np.random.shuffle(idx)
            for s in range(0, len(idx), a.minibatch):
                mb = torch.from_numpy(idx[s:s + a.minibatch])
                logits, v = net(f_obs[mb])
                dist = torch.distributions.Categorical(logits=masked(logits, f_mask[mb]))
                logp = dist.log_prob(f_act[mb])
                ratio = torch.exp(logp - f_logp[mb])
                mb_adv = f_adv[mb]
                mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)
                pg = -torch.min(ratio * mb_adv, torch.clamp(ratio, 1 - a.clip, 1 + a.clip) * mb_adv).mean()
                vloss = ((v.squeeze(-1) - f_ret[mb]) ** 2).mean()
                ent = dist.entropy().mean()
                loss = pg + a.vf * vloss - a.ent * ent
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()

        if upd % a.snapshot_every == 0:
            for pool in pools:
                pool.add_snapshot(net)

        if upd % max(1, n_updates // 10) == 0 or upd == n_updates:
            wr = win_rate(NetPolicy(net, "ppo"), heuristic_policy, a.eval_games, seed=upd)["win_rate"]
            tr = float(np.mean(recent_results[-500:])) if recent_results else 0.0
            log.writerow([upd, total_steps, episodes, round(tr, 4), round(wr, 4), round(time.time() - t0, 1)])
            print(f"[PPO] update {upd}/{n_updates} steps {total_steps} episodes {episodes} "
                  f"train-win {tr:.3f} vs-heuristic {wr:.3f} ({time.time() - t0:.0f}s)", flush=True)

    save_checkpoint(os.path.join(a.out, "ppo.pt"), net, "ppo", {"steps": total_steps})
    print("saved", os.path.join(a.out, "ppo.pt"))


if __name__ == "__main__":
    main()
