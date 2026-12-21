"""
Generate the rules parity fixture used by the Unity EditMode test
(UnityGame/Assets/Tests/Editor/RulesParityTests.cs).

It plays several games with fixed dice/card sequences and records, at every
decision, the observation, the legal mask and the chosen action, plus the
final state. The C# engine replays the same sequences and must match.

    cd AI
    python -m tests.make_parity_fixture
"""
from __future__ import annotations

import json
import os
import random

from environment import game_rules as R


def record_game(seed: int) -> dict:
    r = random.Random(seed)
    dice = [r.randint(1, 6) for _ in range(600)]
    cards = [r.randrange(R.NUM_CARD_TYPES) for _ in range(100)]
    g = R.Game(rng=R.ScriptedRng(dice, cards))
    pick = random.Random(seed + 1)
    steps = []
    g.advance()
    while not g.done:
        mask = g.legal_mask()
        # mix heuristic and random choices so every card path is exercised
        a = R.heuristic_policy(g, g.current) if pick.random() < 0.5 else R.random_policy(g, g.current, pick)
        steps.append({"player": g.current, "obs": [round(float(x), 6) for x in g.observe(g.current)],
                      "mask": [bool(x) for x in mask], "action": int(a)})
        g.step(a)
        g.advance()
    return {"dice": dice, "cards": cards, "steps": steps,
            "final": {"pos": g.pos, "winner": g.winner, "turns": g.turn_count,
                      "cards0": g.cards[0], "cards1": g.cards[1]}}


def main():
    games = [record_game(s) for s in range(8)]
    out = os.path.join("..", "AndroidApp", "app", "src", "test", "resources", "parity_fixture.json")
    with open(out, "w") as f:
        json.dump({"games": games}, f)
    print("wrote", out, sum(len(g["steps"]) for g in games), "decisions")


if __name__ == "__main__":
    main()
