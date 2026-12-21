"""
Self-play opponent pool.

The agent trains against a mix of opponents so it does not overfit to one
style: frozen snapshots of itself (true self-play), the hand-written
heuristic, a random card player and a player who never uses cards.
"""
from __future__ import annotations

import copy
import random
from typing import List

from environment.game_rules import (Game, heuristic_policy, no_cards_policy,
                                    random_policy)

from .networks import NetPolicy


class OpponentPool:
    def __init__(self, kind: str, max_snapshots: int = 10, self_play_prob: float = 0.6,
                 seed: int = 0):
        self.kind = kind
        self.max_snapshots = max_snapshots
        self.self_play_prob = self_play_prob
        self.snapshots: List[NetPolicy] = []
        self.rng = random.Random(seed)
        self.current = heuristic_policy

    def add_snapshot(self, net) -> None:
        snap = copy.deepcopy(net).cpu().eval()
        self.snapshots.append(NetPolicy(snap, self.kind, greedy=False, name=f"snap{len(self.snapshots)}"))
        self.snapshots = self.snapshots[-self.max_snapshots:]

    def sample(self):
        r = self.rng.random()
        if self.snapshots and r < self.self_play_prob:
            # favour recent snapshots
            i = min(len(self.snapshots) - 1, int(len(self.snapshots) * self.rng.random() ** 0.5))
            return self.snapshots[i]
        r = self.rng.random()
        if r < 0.6:
            return heuristic_policy
        if r < 0.85:
            return random_policy
        return no_cards_policy

    def new_episode(self) -> None:
        self.current = self.sample()

    def __call__(self, game: Game, player: int) -> int:
        return self.current(game, player)
