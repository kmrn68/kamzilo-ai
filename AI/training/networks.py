"""Neural networks shared by PPO and DQN, and helpers to turn them into game policies."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from environment.game_rules import NUM_ACTIONS, OBS_DIM, Game

HIDDEN = 128
NEG_INF = -1e9


def mlp(in_dim: int, hidden: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(in_dim, hidden), nn.Tanh(),
                         nn.Linear(hidden, hidden), nn.Tanh())


class ActorCritic(nn.Module):
    """PPO network: shared body, policy logits head and value head (win estimate)."""

    def __init__(self, obs_dim: int = OBS_DIM, n_actions: int = NUM_ACTIONS, hidden: int = HIDDEN):
        super().__init__()
        self.body = mlp(obs_dim, hidden)
        self.pi = nn.Linear(hidden, n_actions)
        self.v = nn.Linear(hidden, 1)
        nn.init.orthogonal_(self.pi.weight, 0.01)
        nn.init.zeros_(self.pi.bias)

    def forward(self, obs: torch.Tensor):
        h = self.body(obs)
        return self.pi(h), self.v(h)


class QNetwork(nn.Module):
    """DQN network (dueling head): one Q value per action."""

    def __init__(self, obs_dim: int = OBS_DIM, n_actions: int = NUM_ACTIONS, hidden: int = HIDDEN):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(obs_dim, hidden), nn.ReLU(),
                                  nn.Linear(hidden, hidden), nn.ReLU())
        self.adv = nn.Linear(hidden, n_actions)
        self.val = nn.Linear(hidden, 1)

    def forward(self, obs: torch.Tensor):
        h = self.body(obs)
        a = self.adv(h)
        v = self.val(h)
        return v + a - a.mean(dim=-1, keepdim=True)


def masked(logits: torch.Tensor, mask) -> torch.Tensor:
    mask = torch.as_tensor(mask, dtype=torch.bool, device=logits.device)
    return torch.where(mask, logits, torch.full_like(logits, NEG_INF))


class NetPolicy:
    """Wraps a network as a (game, player) -> action policy."""

    def __init__(self, net: nn.Module, kind: str, greedy: bool = True, name: str = ""):
        self.net = net.eval()
        self.kind = kind  # "ppo" or "dqn"
        self.greedy = greedy
        self.name = name or kind

    @torch.no_grad()
    def __call__(self, game: Game, player: int) -> int:
        obs = torch.from_numpy(game.observe(player)).unsqueeze(0)
        out = self.net(obs)
        scores = out[0] if self.kind == "ppo" else out
        scores = masked(scores[0], game.legal_mask())
        if self.greedy or self.kind == "dqn":
            return int(torch.argmax(scores))
        return int(torch.distributions.Categorical(logits=scores).sample())


def load_policy(path: str, greedy: bool = True) -> NetPolicy:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    kind = ckpt["kind"]
    net = ActorCritic() if kind == "ppo" else QNetwork()
    net.load_state_dict(ckpt["state_dict"])
    return NetPolicy(net, kind, greedy=greedy, name=kind)


def save_checkpoint(path: str, net: nn.Module, kind: str, extra: dict | None = None) -> None:
    torch.save({"kind": kind, "state_dict": net.state_dict(), **(extra or {})}, path)
