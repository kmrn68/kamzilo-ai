# Snadrix — AI for Snakes & Ladders with cards

**▶ Play it:** https://snadrix.web.app (Android app + web/PWA)

Snadrix is a Snakes & Ladders game with special cards (Shield, Reroll, Ladder Boost, Trap).
The dice are fair, so the only real decisions are **when and where to play cards**.
This repository contains the **AI side**: a Gymnasium environment, PPO and DQN agents trained
with self-play in PyTorch, an evaluation tournament, and export to ONNX. The game apps
(Android / Web) are not part of this repository.

<p align="center">
  <img src="screenshots/menu_snadrix.png" width="22%">
  <img src="screenshots/game_fa.png" width="22%">
  <img src="screenshots/game_multi.png" width="22%">
  <img src="screenshots/online.png" width="22%">
</p>

## Architecture

```
Python (PyTorch, Gymnasium)                      Game apps (not in this repo)
┌─────────────────────────────┐   export_onnx   ┌──────────────────────────────┐
│ game_rules.py  (rules)      │ ─────────────▶  │ Android: ONNX Runtime, offline│
│ game_env.py    (Gym env)    │  *.onnx         │ Web/PWA: pure-JS inference    │
│ train_ppo.py / train_dqn.py │                 │ Kotlin/JS rules = exact port, │
│ self_play.py   (opponents)  │                 │ checked by a parity fixture   │
│ evaluate.py    (tournament) │                 └──────────────────────────────┘
└─────────────────────────────┘
```

- **Observation:** 53 features (positions, die, phase, cards, traps, value of the next 12 cells for both players, landing value with/without +3, expected value of a reroll).
- **Actions:** `Discrete(10)` with an action mask — pass, reroll, ladder boost, shield, trap at opponent +1…+6.
- **Reward:** win +1 / loss −1 / draw 0, plus potential-based shaping (doesn't change the optimal policy).
- **Opponents (self-play pool):** earlier versions of the agent (60%), a hand-written heuristic, random cards, no cards.
- **Network:** shared MLP with policy logits `[1,10]` and value `[1,1]` heads.

Details: [docs/AI_Design.md](docs/AI_Design.md) · rules: [docs/Game_Rules.md](docs/Game_Rules.md)

## Results: PPO vs DQN

PPO trained 4M steps (~10 min CPU), DQN 1.2M steps (~13 min CPU), both with self-play.
Round-robin, 2,000 games per pairing, seats alternating; score = win rate of the row player (±2.2 pts, 95% CI).

| row vs column | PPO | DQN | Heuristic | Random cards | No cards |
|---|---|---|---|---|---|
| **PPO** | — | **65.3%** | **59.9%** | 74.8% | 81.7% |
| **DQN** | 32.9% | — | 43.9% | 60.4% | 67.3% |
| **Heuristic** | 41.9% | 57.5% | — | 66.9% | 77.2% |
| **Random cards** | 25.4% | 38.9% | 32.6% | — | 60.1% |
| **No cards** | 18.5% | 32.6% | 21.3% | 39.8% | — |

<p align="center"><img src="docs/tournament.png" width="70%"></p>

**PPO is the strongest player**: it beats DQN 65% and the hand-written heuristic 60%.
DQN with the same network and inputs stayed below the heuristic (44%).
A key lesson: with only 42 raw inputs both algorithms stayed below the heuristic; adding explicit
features (landing value, reroll value) let PPO pass the heuristic in under 1M steps.
In the game, DQN plays the *Medium* level and PPO the *Hard* and *Expert* levels.

### Training curves

<p align="center"><img src="docs/training_curves.png" width="85%"></p>

Win rate against the heuristic player, measured at checkpoints during self-play training.
PPO passes the heuristic early and stays above it; DQN stays below.

Raw logs: [`AI/models/ppo_log.csv`](AI/models/ppo_log.csv), [`AI/models/dqn_log.csv`](AI/models/dqn_log.csv) · full table: [docs/AI_Evaluation.md](docs/AI_Evaluation.md)

## Run it

```bash
cd AI
pip install -r requirements.txt
python -m training.train_ppo      # or training.train_dqn
python -m training.evaluate       # round-robin tournament -> models/evaluation.json
python -m training.export_onnx    # -> models/snake_ladder_{ppo,dqn}.onnx
pytest tests                      # rules tests
```

## License

Copyright © 2026 Kamran Keshavarz. **All rights reserved.** The code is published for viewing only;
see [LICENSE](LICENSE). "Snadrix" is the name of this game.
