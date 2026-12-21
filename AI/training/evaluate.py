"""
Evaluate and compare policies (PPO vs DQN vs baselines).

    cd AI
    python -m training.evaluate --games 4000

Plays a round-robin tournament (seats alternate every game, same dice seeds
for each pairing) and writes models/evaluation.json and
../Documentation/AI_Evaluation.md.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from collections import Counter

from environment.game_rules import (ACTION_NAMES, Game, PyRng,
                                    heuristic_policy, no_cards_policy,
                                    random_policy)


def play(p0, p1, seed: int, counters=None) -> Game:
    g = Game(rng=PyRng(seed))
    g.advance()
    pols = (p0, p1)
    while not g.done:
        a = pols[g.current](g, g.current)
        if counters is not None:
            counters[g.current][a] += 1
        g.step(a)
        g.advance()
    return g


def win_rate(agent, opponent, games: int, seed: int = 0, action_counts: Counter | None = None) -> dict:
    wins = draws = 0
    turns = 0
    for i in range(games):
        seat = i % 2
        counters = (Counter(), Counter())
        pols = (agent, opponent) if seat == 0 else (opponent, agent)
        g = play(*pols, seed=seed * 1_000_003 + i // 2, counters=counters)
        if action_counts is not None:
            action_counts.update(counters[seat])
        turns += g.turn_count
        if g.winner == seat:
            wins += 1
        elif g.winner == 2:
            draws += 1
    score = (wins + 0.5 * draws) / games
    half = 1.96 * math.sqrt(max(score * (1 - score), 1e-9) / games)
    return {"win_rate": score, "wins": wins, "draws": draws, "games": games,
            "ci95": [round(score - half, 4), round(score + half, 4)],
            "avg_turns": turns / games}


def main():
    from .networks import load_policy

    p = argparse.ArgumentParser()
    p.add_argument("--games", type=int, default=4000)
    p.add_argument("--models", default="models")
    p.add_argument("--report", default=os.path.join("..", "Documentation", "AI_Evaluation.md"))
    a = p.parse_args()

    players = {}
    for kind in ("ppo", "dqn"):
        path = os.path.join(a.models, f"{kind}.pt")
        if os.path.exists(path):
            players[kind.upper()] = load_policy(path)
    players.update({"Heuristic": heuristic_policy, "Random cards": random_policy, "No cards": no_cards_policy})
    names = list(players)

    matrix, usage = {}, {}
    for i, x in enumerate(names):
        usage[x] = Counter()
        for j, y in enumerate(names):
            if i == j:
                continue
            res = win_rate(players[x], players[y], a.games, seed=17 + i * 31 + j, action_counts=usage[x])
            matrix[f"{x} vs {y}"] = res
            print(f"{x:>12} vs {y:<12} win {res['win_rate']:.3f}  CI95 {res['ci95']}", flush=True)

    os.makedirs(a.models, exist_ok=True)
    with open(os.path.join(a.models, "evaluation.json"), "w") as f:
        json.dump({"games_per_pair": a.games, "results": matrix,
                   "action_usage": {k: {ACTION_NAMES[act]: n for act, n in v.items()} for k, v in usage.items()}},
                  f, indent=2)

    lines = ["# AI Evaluation", "",
             f"Round-robin, {a.games} games per pairing, seats alternate. Score = win rate (draw = 0.5),",
             "read as row player's score against the column player. 95% confidence interval ≈ ±"
             f"{1.96 * math.sqrt(0.25 / a.games) * 100:.1f} points.", "",
             "| row vs column | " + " | ".join(names) + " |",
             "|---|" + "---|" * len(names)]
    for x in names:
        cells = []
        for y in names:
            cells.append("—" if x == y else f"{matrix[f'{x} vs {y}']['win_rate'] * 100:.1f}%")
        lines.append(f"| **{x}** | " + " | ".join(cells) + " |")
    lines += ["", "## Decisions taken (all games of each player)", "",
              "| player | " + " | ".join(ACTION_NAMES) + " |", "|---|" + "---|" * len(ACTION_NAMES)]
    for x in names:
        tot = sum(usage[x].values()) or 1
        lines.append(f"| {x} | " + " | ".join(f"{usage[x][k] / tot * 100:.1f}%" for k in range(len(ACTION_NAMES))) + " |")
    os.makedirs(os.path.dirname(a.report), exist_ok=True)
    with open(a.report, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("wrote", a.report)


if __name__ == "__main__":
    main()
