"""
Gymnasium environment for Snake & Ladders AI.

The learning agent plays one seat (chosen at random each episode); the other
seat is driven by an `opponent` policy, which is how self-play works: the
training scripts plug in frozen snapshots of the agent itself.

Only real decisions are exposed: steps where a player has a single legal
action (for example, no cards to play) are skipped automatically.

info["action_mask"] holds the legal actions (bool[10]) for the next step.
Reward: +1 win, -1 loss, 0 draw, plus optional potential-based shaping on
the position lead (does not change the optimal policy).
"""
from __future__ import annotations

import random
from typing import Callable, Optional

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .game_rules import (BOARD_SIZE, NUM_ACTIONS, OBS_DIM, Game, PyRng,
                         random_policy)

# opponent signature: (game, player) -> action
Opponent = Callable[[Game, int], int]


class SnakeLaddersEnv(gym.Env):
    metadata = {"render_modes": ["ansi"]}

    def __init__(self, opponent: Optional[Opponent] = None, shaping: float = 0.1,
                 gamma: float = 0.99, seed: Optional[int] = None):
        super().__init__()
        self.observation_space = spaces.Box(-1.0, 1.0, shape=(OBS_DIM,), dtype=np.float32)
        self.action_space = spaces.Discrete(NUM_ACTIONS)
        self.opponent: Opponent = opponent or random_policy
        self.shaping = shaping
        self.gamma = gamma
        self._seed_rng = random.Random(seed)
        self.game: Game = Game()
        self.me = 0

    # potential: position lead, scaled
    def _phi(self) -> float:
        return self.shaping * (self.game.pos[self.me] - self.game.pos[1 - self.me]) / BOARD_SIZE

    def _run_until_agent(self) -> None:
        g = self.game
        g.advance()
        while not g.done and g.current != self.me:
            g.step(self.opponent(g, g.current))
            g.advance()

    def _info(self):
        return {"action_mask": self.game.legal_mask(), "phase": self.game.phase}

    def reset(self, *, seed: Optional[int] = None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._seed_rng.seed(seed)
        if hasattr(self.opponent, "new_episode"):
            self.opponent.new_episode()  # self-play pool picks this episode's opponent
        while True:
            self.game = Game(rng=PyRng(self._seed_rng.getrandbits(32)))
            self.me = self._seed_rng.randrange(2)
            self._run_until_agent()
            if not self.game.done:
                break
        return self.game.observe(self.me), self._info()

    def step(self, action: int):
        phi0 = self._phi()
        self.game.step(int(action))
        self._run_until_agent()
        g = self.game
        terminated = g.done
        reward = 0.0
        if terminated:
            reward = 1.0 if g.winner == self.me else (-1.0 if g.winner == 1 - self.me else 0.0)
            reward -= phi0  # potential of terminal state is 0
        else:
            reward += self.gamma * self._phi() - phi0
        return g.observe(self.me), float(reward), terminated, False, self._info()

    def render(self):
        g = self.game
        return (f"turn {g.turn_count} | P0 {g.pos[0]} cards {g.cards[0]} | "
                f"P1 {g.pos[1]} cards {g.cards[1]} | to move P{g.current} phase {g.phase} dice {g.dice}")


gym.register(id="SnakeLadders-v0", entry_point=SnakeLaddersEnv)
