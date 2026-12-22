<p align="center"><img src="assets/logos/kamzilo.png" width="420" alt="Kamzilo"></p>

<h3 align="center">Many Games. One World.</h3>

<p align="center"><b>▶ Play now: <a href="https://kamzilo.web.app">kamzilo.web.app</a></b> · Android app + web (PWA, works on iPhone) · Persian & English</p>

**Kamzilo** (کامزیلو) is a collection of five classic board games, each with its own computer opponent,
online rooms with chat, random matchmaking, player accounts, per-game levels, groups, clans and clan wars.
This repository shows how the game AI works and holds the **Python reinforcement-learning code behind all five games**.
The app itself (Android, web, online backend) is private.

<p align="center">
  <img src="screenshots/kamzilo_menu.png" width="24%">
  <img src="screenshots/table_games.png" width="70%">
</p>

## The games

| | Game | What it is | Players | Computer opponent |
|---|---|---|---|---|
| <img src="assets/logos/snake.webp" width="90"> | **Snadrix**<br>مار و پله | Snakes & Ladders with magic cards: Shield, Reroll, Ladder Boost, Trap | 2–8 | Neural networks trained with reinforcement learning (PPO, DQN) |
| <img src="assets/logos/dooz.webp" width="90"> | **Ticrix**<br>دوز | Gomoku-style: 9×9 board, four in a row wins | 2 | AlphaZero-style network + tree search |
| <img src="assets/logos/dots.webp" width="90"> | **Dotrix**<br>نقطه‌بازی | Dots and Boxes on a 5×5 grid: draw lines, close boxes | 2–4 | Deep Q-learning + exact endgame solver |
| <img src="assets/logos/ludo.webp" width="90"> | **Ludrix**<br>منچ | Ludo: a 6 to enter, exact roll to reach home, 6 rolls again | 2–4 | TD(λ) self-play |
| <img src="assets/logos/backgammon.webp" width="90"> | **Nardex**<br>تخته نرد | Backgammon, multi-round matches with gammons | 2 | TD(λ) self-play (as in TD-Gammon) + one-roll lookahead |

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

## The other four games: one trained model each

Nardex, Ludrix, Ticrix and Dotrix each have their own model. All four learned **only by playing against themselves**:
no human games, no prepared data, on a normal 4-core CPU. The networks are small (26 to 70 thousand weights) and run offline
on the phone (pure Kotlin) and in the browser (pure JavaScript). None of them looks at future dice.

| Game | Learned with | Self-play games | Training time | Weights | Win rate vs. the earlier hand-written AI |
|---|---|---|---|---|---|
| [**Nardex**](#nardex-backgammon-tdλ) | TD(λ), as in TD-Gammon | 1.17 M | ~25 min | 37,731 | **76%** (±3) |
| [**Ludrix**](#ludrix-ludo-tdλ) | TD(λ) | 1.37 M | ~14 min | 70,436 | **61%** (±1) |
| [**Ticrix**](#ticrix-four-in-a-row-alphazero-style) | AlphaZero-style network + tree search | 172 k | ~45 min | 26,180 | **60%** (±5) |
| [**Dotrix**](#dotrix-dots-and-boxes-deep-q-learning) | Deep Q-learning, Q(λ) | 1.12 M | ~54 min | 36,724 | **80%** (±5) |

### Nardex (backgammon): TD(λ)

<img src="assets/logos/backgammon.webp" width="80" align="right" alt="Nardex">

The dice are random, so the skill is in **which position you leave behind**. The model learns to judge positions.

- **Input:** 202 features: checkers on every point for both sides, on the bar, borne off, pip counts, whether the two sides still have contact, whether a gammon is still possible.
- **Network:** 202 → 160 → 32 → 3. It outputs the chance to win, to win a gammon and to lose a gammon.
- **Learning:** temporal-difference learning. After each game, every prediction is pulled towards the predictions that came later and the real result (λ = 0.7). This is the method of TD-Gammon.
- **Playing:** it lists every legal way to play the dice and takes the position that is worst for the opponent. When the best plays are close, Expert compares up to four of them over all 21 possible rolls of the opponent.
- **Result:** 76% wins in 600 games, the clearest gain of the two dice games.

### Ludrix (ludo): TD(λ)

<img src="assets/logos/ludo.webp" width="80" align="right" alt="Ludrix">

After the die there are at most four choices: **which piece to move**. Run, capture, enter, or get out of danger?

- **Input:** 516 features, 129 for each corner of the board: is someone sitting there, pieces waiting, the cell of every piece, and which pieces an opponent could capture with one roll.
- **Network:** 516 → 128 → 32 → 4. It outputs **every player's** chance to win, so one model plays with 2, 3 and 4 players.
- **Learning:** TD(λ) with λ = 0.8. Half of the training games had two players, a quarter three, a quarter four.
- **Playing:** it tries each legal move and keeps the one with the highest chance to win.
- **Result:** 61% wins with two players (10,000 games). Alone against earlier AIs it wins 42% with three players (equal strength would be 33%) and 35% with four (equal: 25%). Luck decides much of a ludo game, so 61% is a real but limited edge.

### Ticrix (four in a row): AlphaZero-style

<img src="assets/logos/dooz.webp" width="80" align="right" alt="Ticrix">

There is no luck here, only **reading ahead**. So the network does not play alone; it guides a tree search.

- **Input:** eight 9×9 layers: my stones, the opponent's stones, cells that must be blocked, cells that make one or two threats for each side, and a layer of ones.
- **Network:** three 3×3 convolution layers with 32 channels. It outputs how promising each of the 81 cells is, and who is winning.
- **Learning:** as in AlphaZero. A Monte Carlo tree search (64 positions per move) plays against itself, 384 games at a time. The network learns to predict the move the search chose and the final result, using all 8 mirrored and turned boards.
- **Playing:** Expert searches up to 400 positions per move, Medium and Hard 60. A second search follows chains of forced moves (threat, the only answer, next threat) to find sure wins.
- **Result:** 60% wins in 400 games. The first player has a big advantage: the model won 84% of the games it started and 37% of the others.
- **What the network adds:** the same search with the network switched off won only 10% of 200 games.

### Dotrix (dots and boxes): deep Q-learning

<img src="assets/logos/dots.webp" width="80" align="right" alt="Dotrix">

Every line is safe at first; later **every line gives something away**, and the winner is the one who controls the chains.

- **Input:** 141 features: the 60 lines, boxes with two or three sides, number of players, how many safe lines are left, and how many chains of length 1, 2 and 3 or more there are.
- **Network:** 141 → 192 → 48 → 4. It outputs how many of the open boxes each player will still get.
- **Learning:** the value of a line is the boxes it closes plus the value of the position after it. The best line of the next position is the learning target (Q-learning), and Watkins' Q(λ) carries results back faster. 3% of the moves are random, and games start with up to 24 random lines so it sees many positions.
- **Playing:** Medium looks one line ahead, Hard two, Expert three. With two players the end is solved exactly (last 9 lines at Hard, 15 at Expert).
- **Result:** 80% with two players (300 games) and 53% with three (equal: 33%).
- **Where it did not help:** with four players it was no better than the hand-written AI (about 25%), so the hand-written AI still plays there.
- **A key lesson:** at first training became unstable, because always learning from the *best* next line makes the network overestimate. Scaling its predictions so that they add up to the boxes really left fixed it.

### Results

<p align="center"><img src="docs/table_games_results.png" width="80%" alt="Win rate of each trained model against the earlier hand-written AI"></p>

Trained model against the hand-written AI it replaced, both at Expert level, with seats alternating. The dashed mark is where two equally strong
players would be: 50%, 33% or 25%, depending on the number of players. Ticrix games started with a random first stone
and Dotrix games with four random lines, so that the games differ. A draw counts as a shared win.

### Training curves

<p align="center"><img src="docs/table_games_training.png" width="80%" alt="Win rate of each checkpoint against the one before it"></p>

Each point is the current network against the one from the previous checkpoint; the first point is against an untrained network.
Above 50% means it is still improving. Nardex, Ludrix and Ticrix learn most in the first checkpoints, while Dotrix keeps improving for longer.
This differs from the Snadrix chart, which measures against a fixed opponent. Ticrix has only 200 test games per point, so small steps don't show;
its prediction errors kept falling until the end ([log](AI/models/table_games/ticrix_log.csv)).

### Levels

Easy plays at random. Medium and Hard use the model but make a random-style move 30% and 6% of the time. Expert makes none and searches deepest.

Design details (Persian): [docs/Table_Games_AI.md](docs/Table_Games_AI.md) · rules (Persian): [docs/Table_Games_Rules.md](docs/Table_Games_Rules.md) · full numbers: [`evaluation.json`](AI/models/table_games/evaluation.json) · how to train: [`AI/table_games`](AI/table_games/README.md)

## License

Copyright © 2026 Kamran Keshavarz. **All rights reserved.** Kamzilo, Snadrix, Ticrix, Dotrix, Ludrix and Nardex
are names of this project, and the logos are its artwork. The code here is published for viewing only; see [LICENSE](LICENSE).
..