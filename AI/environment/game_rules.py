"""
Snake & Ladders AI — rules engine (reference implementation).

This file is the single source of truth for the rules. The C# port in
UnityGame/Assets/Scripts/Core/GameRules.cs must behave identically; the
parity fixture produced by AI/tests/make_parity_fixture.py checks that.

Rules summary
-------------
* 100-cell board, two players, both start at 0 (off the board).
* Classic snakes and ladders layout (see SNAKES / LADDERS).
* A move that would overshoot 100 is cancelled (the player stays put).
* Each player starts with one of each special card, and can hold at most
  MAX_CARDS_PER_TYPE of each type. Landing on a CARD_CELL draws a random card.

Turn structure (three decision phases):

  PRE_ROLL   pass, or play TRAP on a cell 1..6 ahead of the opponent
  POST_ROLL  the die is shown: accept, REROLL (once per turn) or
             LADDER BOOST (+3 to this roll)
  SNAKE      only when landing on a snake head while holding a SHIELD:
             fall down, or play SHIELD to stay on the head

A trap sends the opponent who ends a move on it back TRAP_PENALTY cells,
then it disappears. Each player has at most one trap on the board; playing
another moves it.

The dice are always fair and random for both players; the AI only decides
how to use its cards.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Protocol

import numpy as np

# --------------------------------------------------------------------------
# Board
# --------------------------------------------------------------------------
BOARD_SIZE = 100

LADDERS = {1: 38, 4: 14, 9: 31, 21: 42, 28: 84, 36: 44, 51: 67, 71: 91, 80: 100}
SNAKES = {16: 6, 47: 26, 49: 11, 56: 53, 62: 19, 64: 60, 87: 24, 93: 73, 95: 75, 98: 78}
CARD_CELLS = (12, 33, 45, 58, 69, 83)

# --------------------------------------------------------------------------
# Cards, phases, actions
# --------------------------------------------------------------------------
SHIELD, REROLL, BOOST, TRAP = 0, 1, 2, 3
CARD_NAMES = ("shield", "reroll", "ladder_boost", "trap")
NUM_CARD_TYPES = 4
START_CARDS = (1, 1, 1, 1)
MAX_CARDS_PER_TYPE = 2

BOOST_STEPS = 3
TRAP_PENALTY = 8
MAX_TURNS = 400  # total turns (both players) before the game is a draw

PRE_ROLL, POST_ROLL, SNAKE = 0, 1, 2
PHASE_NAMES = ("pre_roll", "post_roll", "snake")

A_PASS = 0          # pre-roll: no trap / post-roll: accept die / snake: fall
A_REROLL = 1
A_BOOST = 2
A_SHIELD = 3
A_TRAP_BASE = 4     # actions 4..9 = trap at opponent position + 1..6
NUM_ACTIONS = 10
ACTION_NAMES = ("pass", "reroll", "ladder_boost", "shield",
                "trap+1", "trap+2", "trap+3", "trap+4", "trap+5", "trap+6")

LOOKAHEAD = 12
EXTRA_FEATURES = 11  # explicit roll outcomes + dice one-hot (see observe)
OBS_DIM = 18 + 2 * LOOKAHEAD + EXTRA_FEATURES  # = 53


class Rng(Protocol):
    def roll_dice(self) -> int: ...
    def draw_card(self) -> int: ...


class PyRng:
    """Default random source."""

    def __init__(self, seed: Optional[int] = None):
        self._r = random.Random(seed)

    def roll_dice(self) -> int:
        return self._r.randint(1, 6)

    def draw_card(self) -> int:
        return self._r.randrange(NUM_CARD_TYPES)


class ScriptedRng:
    """Replays fixed sequences (used by the C#/Python parity fixture)."""

    def __init__(self, dice: List[int], cards: List[int]):
        self.dice, self.cards = list(dice), list(cards)
        self.di = self.ci = 0

    def roll_dice(self) -> int:
        v = self.dice[self.di % len(self.dice)]
        self.di += 1
        return v

    def draw_card(self) -> int:
        v = self.cards[self.ci % len(self.cards)]
        self.ci += 1
        return v


def is_special(cell: int) -> bool:
    return cell in LADDERS or cell in SNAKES


@dataclass
class Game:
    rng: Rng = field(default_factory=PyRng)
    pos: List[int] = field(default_factory=lambda: [0, 0])
    cards: List[List[int]] = field(default_factory=lambda: [list(START_CARDS), list(START_CARDS)])
    trap_cell: List[int] = field(default_factory=lambda: [-1, -1])
    current: int = 0
    phase: int = PRE_ROLL
    dice: int = 0
    rerolled: bool = False
    pending_snake: int = -1
    turn_count: int = 0
    winner: int = -1      # -1 none, 0/1 player, 2 draw
    events: List[tuple] = field(default_factory=list)

    @property
    def done(self) -> bool:
        return self.winner != -1

    # ------------------------------------------------------------------
    # Legal actions
    # ------------------------------------------------------------------
    def trap_target(self, action: int) -> int:
        return self.pos[1 - self.current] + (action - A_TRAP_BASE + 1)

    def legal_mask(self) -> np.ndarray:
        m = np.zeros(NUM_ACTIONS, dtype=bool)
        if self.done:
            return m
        me = self.current
        m[A_PASS] = True
        if self.phase == PRE_ROLL:
            if self.cards[me][TRAP] > 0:
                for a in range(A_TRAP_BASE, NUM_ACTIONS):
                    t = self.trap_target(a)
                    if 1 <= t <= BOARD_SIZE - 1 and not is_special(t):
                        m[a] = True
        elif self.phase == POST_ROLL:
            if self.cards[me][REROLL] > 0 and not self.rerolled:
                m[A_REROLL] = True
            if self.cards[me][BOOST] > 0 and self.pos[me] + self.dice + BOOST_STEPS <= BOARD_SIZE:
                m[A_BOOST] = True
        elif self.phase == SNAKE:
            m[A_SHIELD] = self.cards[me][SHIELD] > 0
        return m

    # ------------------------------------------------------------------
    # Transitions
    # ------------------------------------------------------------------
    def step(self, action: int) -> None:
        if self.done:
            raise RuntimeError("game is over")
        if not self.legal_mask()[action]:
            raise ValueError(f"illegal action {action} in phase {PHASE_NAMES[self.phase]}")
        me = self.current
        if self.phase == PRE_ROLL:
            if action >= A_TRAP_BASE:
                t = self.trap_target(action)
                self.cards[me][TRAP] -= 1
                self.trap_cell[me] = t
                self.events.append(("trap_placed", me, t))
            self.dice = self.rng.roll_dice()
            self.events.append(("roll", me, self.dice))
            self.phase = POST_ROLL
        elif self.phase == POST_ROLL:
            if action == A_REROLL:
                self.cards[me][REROLL] -= 1
                self.rerolled = True
                self.dice = self.rng.roll_dice()
                self.events.append(("reroll", me, self.dice))
            elif action == A_BOOST:
                self.cards[me][BOOST] -= 1
                self.events.append(("boost", me, BOOST_STEPS))
                self._move(self.dice + BOOST_STEPS)
            else:
                self._move(self.dice)
        elif self.phase == SNAKE:
            if action == A_SHIELD:
                self.cards[me][SHIELD] -= 1
                self.events.append(("shield", me, self.pos[me]))
            else:
                self.pos[me] = SNAKES[self.pending_snake]
                self.events.append(("snake", me, self.pos[me]))
            self.pending_snake = -1
            self._after_landing()

    def _move(self, steps: int) -> None:
        me = self.current
        target = self.pos[me] + steps
        if target > BOARD_SIZE:
            self.events.append(("overshoot", me, self.pos[me]))
            self._end_turn()
            return
        self.pos[me] = target
        self.events.append(("move", me, target))
        if target in LADDERS:
            self.pos[me] = LADDERS[target]
            self.events.append(("ladder", me, self.pos[me]))
        elif target in SNAKES:
            if self.cards[me][SHIELD] > 0:
                self.pending_snake = target
                self.phase = SNAKE
                return
            self.pos[me] = SNAKES[target]
            self.events.append(("snake", me, self.pos[me]))
        self._after_landing()

    def _after_landing(self) -> None:
        me, opp = self.current, 1 - self.current
        if self.pos[me] == BOARD_SIZE:
            self.winner = me
            self.events.append(("win", me, BOARD_SIZE))
            return
        if self.pos[me] == self.trap_cell[opp]:
            self.pos[me] = max(0, self.pos[me] - TRAP_PENALTY)
            self.trap_cell[opp] = -1
            self.events.append(("trapped", me, self.pos[me]))
        elif self.pos[me] in CARD_CELLS:
            c = self.rng.draw_card()
            if self.cards[me][c] < MAX_CARDS_PER_TYPE:
                self.cards[me][c] += 1
                self.events.append(("card", me, c))
        self._end_turn()

    def _end_turn(self) -> None:
        self.turn_count += 1
        if self.turn_count >= MAX_TURNS:
            self.winner = 2
            self.events.append(("draw", -1, 0))
            return
        self.current = 1 - self.current
        self.phase = PRE_ROLL
        self.dice = 0
        self.rerolled = False

    def advance(self) -> None:
        """Play every forced step (only one legal action) until a real decision or the end."""
        while not self.done:
            m = self.legal_mask()
            if m.sum() > 1:
                return
            self.step(int(np.argmax(m)))

    # ------------------------------------------------------------------
    # Observation
    # ------------------------------------------------------------------
    def cell_value(self, cell: int, player: int) -> float:
        """What landing on `cell` is worth to `player`, normalised."""
        if cell > BOARD_SIZE:
            return 0.0
        delta = 0
        if cell in LADDERS:
            delta = LADDERS[cell] - cell
        elif cell in SNAKES:
            delta = SNAKES[cell] - cell
        elif cell == self.trap_cell[1 - player]:
            delta = -TRAP_PENALTY
        v = delta / 50.0
        if cell in CARD_CELLS:
            v += 0.1
        return v

    def observe(self, player: int) -> np.ndarray:
        o = np.zeros(OBS_DIM, dtype=np.float32)
        opp = 1 - player
        o[0] = self.pos[player] / BOARD_SIZE
        o[1] = self.pos[opp] / BOARD_SIZE
        o[2] = self.dice / 6.0
        o[3 + self.phase] = 1.0
        for c in range(NUM_CARD_TYPES):
            o[6 + c] = self.cards[player][c] / MAX_CARDS_PER_TYPE
            o[10 + c] = self.cards[opp][c] / MAX_CARDS_PER_TYPE
        o[14] = max(self.trap_cell[player], 0) / BOARD_SIZE
        o[15] = max(self.trap_cell[opp], 0) / BOARD_SIZE
        o[16] = 1.0 if self.rerolled else 0.0
        if self.pending_snake > 0:
            o[17] = (self.pending_snake - SNAKES[self.pending_snake]) / BOARD_SIZE
        for k in range(1, LOOKAHEAD + 1):
            o[17 + k] = self.cell_value(self.pos[player] + k, player)
            o[17 + LOOKAHEAD + k] = self.cell_value(self.pos[opp] + k, opp)
        # explicit outcomes of the current roll, so the network does not have to
        # "look up" the right lookahead cell from the die value
        b = 18 + 2 * LOOKAHEAD
        me = self.pos[player]
        if self.dice > 0:
            land, boosted = me + self.dice, me + self.dice + BOOST_STEPS
            o[b + 0] = self.cell_value(land, player)
            o[b + 1] = self.cell_value(boosted, player)
            o[b + 2] = 1.0 if land > BOARD_SIZE else 0.0
            o[b + 3] = 1.0 if boosted > BOARD_SIZE else 0.0
            o[b + 5 + self.dice - 1] = 1.0
        # average value of a fresh roll (what a reroll is worth, ignoring overshoot)
        o[b + 4] = sum(self.cell_value(me + d, player) for d in range(1, 7)) / 6.0
        return o


# --------------------------------------------------------------------------
# Simple non-learning policies (baselines and the "Easy" difficulty)
# policy signature: (game, player) -> action
# --------------------------------------------------------------------------
Policy = Callable[[Game, int], int]


def random_policy(game: Game, player: int, rng=random) -> int:
    legal = np.flatnonzero(game.legal_mask())
    return int(rng.choice(legal))


def no_cards_policy(game: Game, player: int) -> int:
    return A_PASS


def heuristic_policy(game: Game, player: int) -> int:
    """Hand-written strategy a decent human might use."""
    m = game.legal_mask()
    me, opp = player, 1 - player
    if game.phase == PRE_ROLL:
        if game.pos[opp] >= game.pos[me] and game.pos[opp] >= 40:
            # trap the cell the opponent reaches most often that is not already special
            for off in (4, 3, 5, 2, 6, 1):
                a = A_TRAP_BASE + off - 1
                if m[a]:
                    return a
        return A_PASS
    if game.phase == POST_ROLL:
        land = game.pos[me] + game.dice
        bad = land in SNAKES or land == game.trap_cell[opp]
        if m[A_BOOST]:
            boosted = land + BOOST_STEPS
            if boosted == BOARD_SIZE or (boosted in LADDERS and LADDERS[boosted] - boosted > 6):
                return A_BOOST
            if bad and boosted not in SNAKES and boosted != game.trap_cell[opp]:
                return A_BOOST
        if bad and m[A_REROLL]:
            return A_REROLL
        return A_PASS
    if game.phase == SNAKE:
        drop = game.pending_snake - SNAKES[game.pending_snake]
        return A_SHIELD if drop >= 10 else A_PASS
    return A_PASS


def play_game(p0: Policy, p1: Policy, seed: Optional[int] = None) -> Game:
    g = Game(rng=PyRng(seed))
    g.advance()
    pols = (p0, p1)
    while not g.done:
        g.step(pols[g.current](g, g.current))
        g.advance()
    return g
