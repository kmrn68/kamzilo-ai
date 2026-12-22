<p align="center"><img src="assets/logos/kamzilo.png" width="420" alt="Kamzilo"></p>

<h3 align="center">Many Games. One World.</h3>

<p align="center"><b>▶ Play now: <a href="https://kamzilo.web.app">kamzilo.web.app</a></b> · Android app + web (PWA, works on iPhone) · Persian & English</p>

**Kamzilo** (کامزیلو) is a collection of five classic board games, each with its own computer opponent,
online rooms with chat, random matchmaking, player accounts, per-game levels, groups, clans and clan wars.
This repository shows how the game AI works and holds the **Python reinforcement-learning code behind Snadrix**.
The app itself (Android, web, online backend) is private.

<p align="center">
  <img src="screenshots/kamzilo_menu.png" width="24%">
  <img src="screenshots/table_games.png" width="70%">
</p>

## The games

| | Game | What it is | Players | Computer opponent |
|---|---|---|---|---|
| <img src="assets/logos/snake.webp" width="90"> | **Snadrix**<br>مار و پله | Snakes & Ladders with magic cards: Shield, Reroll, Ladder Boost, Trap | 2–8 | Neural networks trained with reinforcement learning (PPO, DQN) |
| <img src="assets/logos/dooz.webp" width="90"> | **Ticrix**<br>دوز | Gomoku-style: 9×9 board, four in a row wins | 2 | Alpha-beta search |
| <img src="assets/logos/dots.webp" width="90"> | **Dotrix**<br>نقطه‌بازی | Dots and Boxes on a 5×5 grid: draw lines, close boxes | 2–4 | Chain rules + exact endgame solver |
| <img src="assets/logos/ludo.webp" width="90"> | **Ludrix**<br>منچ | Ludo: a 6 to enter, exact roll to reach home, 6 rolls again | 2–4 | Move scoring with a danger estimate |
| <img src="assets/logos/backgammon.webp" width="90"> | **Nardex**<br>تخته نرد | Backgammon, multi-round matches with gammons | 2 | Position evaluation + one-roll lookahead |

Every game has four levels (Easy, Medium, Hard, Expert), can be played against the computer, on one phone, or online.
Online, all phones run the same game from a shared random seed and only the players' decisions are sent,
so Android and web players play together. If a player drops, the computer takes over their seat.

## How the AI works

### Snadrix: reinforcement learning

The dice in Snakes & Ladders are fair, so the only real decisions are **when and where to play cards**.
A policy network learns this by playing millions of games against itself, and is then exported to ONNX
and run on the phone (ONNX Runtime) and in the browser (a small pure-JS inference engine), fully offline.
Two algorithms were trained and compared; PPO won and plays the Hard and Expert levels, DQN plays Medium.

### Architecture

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

### Results: PPO vs DQN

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

#### Training curves

<p align="center"><img src="docs/training_curves.png" width="85%"></p>

Win rate against the heuristic player, measured at checkpoints during self-play training.
PPO passes the heuristic early and stays above it; DQN stays below.

Raw logs: [`AI/models/ppo_log.csv`](AI/models/ppo_log.csv), [`AI/models/dqn_log.csv`](AI/models/dqn_log.csv) · full table: [docs/AI_Evaluation.md](docs/AI_Evaluation.md)

### Run the training code

```bash
cd AI
pip install -r requirements.txt
python -m training.train_ppo      # or training.train_dqn
python -m training.evaluate       # round-robin tournament -> models/evaluation.json
python -m training.export_onnx    # -> models/snake_ladder_{ppo,dqn}.onnx
pytest tests                      # rules tests
```

## The other four games: search and heuristics

These games use classic game-AI techniques, not trained networks. None of them looks at future dice.

- **Ticrix (دوز):** alpha-beta search over the most promising cells, scored by open lines of 1–3 stones. Search depth grows with the level (1, 3, 6 plies at Medium, Hard, Expert).
- **Dotrix (نقطه‌بازی):** takes free boxes, avoids drawing the third side of a box, and in two-player endgames solves the rest of the game exactly. The Expert level keeps control of long chains by giving away the last two boxes.
- **Ludrix (منچ):** scores each legal move by progress, entering, reaching home, captures, freeing the start cell, and how many opponents sit 1–6 cells behind the piece before and after the move.
- **Nardex (تخته نرد):** evaluates positions (pip count, made points and primes, checkers on the bar, blots weighted by how many of the 36 rolls can hit them, separate race play). Expert also looks one roll ahead: the opponent's best reply to each of the 21 possible rolls.
- **Levels:** easier levels play a random move some of the time (100%, 30%, 6%, 0% from Easy to Expert) on top of a shallower search.

## License

Copyright © 2026 Kamran Keshavarz. **All rights reserved.** Kamzilo, Snadrix, Ticrix, Dotrix, Ludrix and Nardex
are names of this project, and the logos are its artwork. The code here is published for viewing only; see [LICENSE](LICENSE).
