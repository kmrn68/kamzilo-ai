# Training code for Ticrix, Dotrix, Ludrix and Nardex

One model per game, learned only by playing against itself: no human games, no prepared data.

| Game | Method | File | What the network predicts |
|---|---|---|---|
| Nardex (backgammon) | TD(λ), as in TD-Gammon | `nardex.py` | chance to win, to win a gammon, to lose a gammon |
| Ludrix (ludo, 2–4 players) | TD(λ) on the position after a move | `ludrix.py` | every player's chance to win |
| Ticrix (9×9, four in a row) | AlphaZero-style: conv net + MCTS | `ticrix.py` | promising cells, and who is winning |
| Dotrix (dots and boxes, 2–4 players) | deep Q-learning, Watkins' Q(λ) | `dotrix.py` | boxes each player will still get |

The rules of each game are written with Numba inside its file, so training is fast on a normal CPU.
`tdnet.py` is the small network used by all of them except Ticrix (PyTorch).

```bash
cd AI
pip install -r requirements.txt
python -m table_games.nardex --minutes 25
python -m table_games.ludrix --minutes 14
python -m table_games.ticrix --minutes 45
python -m table_games.dotrix --minutes 54
```

Each run writes its weights (`.bin`, float32) and training log to `models/table_games/`.
The published Dotrix model was trained in two sittings (`--resume`). Results against the earlier
hand-written players are in [`models/table_games/evaluation.json`](../models/table_games/evaluation.json);
they were measured with the app's own code, which is not in this repository.
