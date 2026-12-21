"""Unit tests for the rules engine:  cd AI && python -m pytest tests"""
import numpy as np

from environment import game_rules as R
from environment.game_env import SnakeLaddersEnv


def game(dice, cards=(0,)):
    return R.Game(rng=R.ScriptedRng(list(dice), list(cards)))


def test_ladder_and_turn_passes():
    g = game([1, 2])
    g.step(R.A_PASS)            # P0 pre-roll -> dice 1
    g.step(R.A_PASS)            # accept: 1 -> ladder to 38
    assert g.pos[0] == 38 and g.current == 1


def test_overshoot_cancels_move():
    g = game([5])
    g.pos[0] = 97
    g.step(R.A_PASS)
    assert not g.legal_mask()[R.A_BOOST]   # 97+5+3 > 100
    g.step(R.A_PASS)
    assert g.pos[0] == 97 and g.current == 1


def test_shield_decision_on_snake():
    g = game([4])
    g.pos[0] = 12 - 0           # 12 + 4 = 16 = snake head
    g.step(R.A_PASS)
    g.step(R.A_PASS)
    assert g.phase == R.SNAKE and g.legal_mask()[R.A_SHIELD]
    g.step(R.A_SHIELD)
    assert g.pos[0] == 16 and g.cards[0][R.SHIELD] == 0


def test_no_shield_falls_automatically():
    g = game([4])
    g.pos[0] = 12
    g.cards[0][R.SHIELD] = 0
    g.step(R.A_PASS)
    g.step(R.A_PASS)
    assert g.pos[0] == 6


def test_trap_sends_back():
    g = game([1, 3, 2])
    g.pos = [40, 10]
    g.step(R.A_TRAP_BASE + 2)    # P0 traps cell 13 (10 + 3)
    assert g.trap_cell[0] == 13
    g.step(R.A_PASS)             # P0 accepts 1 -> 41
    g.step(R.A_PASS)             # P1 pre-roll -> 3
    g.step(R.A_PASS)             # 10 + 3 = 13 -> trapped -> 5
    assert g.pos[1] == 5 and g.trap_cell[0] == -1


def test_reroll_once_per_turn():
    g = game([2, 5])
    g.cards[0][R.REROLL] = 2
    g.step(R.A_PASS)
    g.step(R.A_REROLL)
    assert g.dice == 5 and not g.legal_mask()[R.A_REROLL]


def test_card_cell_draw_capped():
    g = game([2], cards=[R.BOOST])
    g.pos[0] = 10                # 10 + 2 = 12, a card cell
    g.cards[0][R.BOOST] = 2
    g.step(R.A_PASS)
    g.step(R.A_PASS)
    assert g.cards[0][R.BOOST] == 2


def test_env_episode_and_mask():
    env = SnakeLaddersEnv(seed=0)
    obs, info = env.reset(seed=0)
    assert obs.shape == (R.OBS_DIM,) and info["action_mask"].sum() > 1
    done = False
    while not done:
        a = int(np.flatnonzero(info["action_mask"])[-1])
        obs, r, done, _, info = env.step(a)
    assert -1.2 <= r <= 1.2
