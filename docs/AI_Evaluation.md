# AI Evaluation

**خلاصه:** PPO قوی‌ترین بازیکن است: ۶۰٪ برد در برابر قانون دستی، ۶۵٪ در برابر DQN و ۸۲٪ در برابر بازیکنی که کارت نمی‌زند. DQN با همان شبکه و ورودی ضعیف‌تر از قانون دستی ماند (۴۴٪)، پس برای سطح «متوسط» استفاده می‌شود و PPO برای «سخت» و «حرفه‌ای».
چون تاس تصادفی است، حتی بهترین سیاست هم همه بازی‌ها را نمی‌برد؛ این درصدها یعنی استفاده درست از کارت‌ها چقدر شانس برد را بالا می‌برد.

Training: PPO 4M steps (~10 min CPU), DQN 1.2M steps (~13 min CPU), both with self-play. Curves: `AI/models/ppo_log.csv`, `AI/models/dqn_log.csv`.

Round-robin, 2000 games per pairing, seats alternate. Score = win rate (draw = 0.5),
read as row player's score against the column player. 95% confidence interval ≈ ±2.2 points.

| row vs column | PPO | DQN | Heuristic | Random cards | No cards |
|---|---|---|---|---|---|
| **PPO** | — | 65.3% | 59.9% | 74.8% | 81.7% |
| **DQN** | 32.9% | — | 43.9% | 60.4% | 67.3% |
| **Heuristic** | 41.9% | 57.5% | — | 66.9% | 77.2% |
| **Random cards** | 25.4% | 38.9% | 32.6% | — | 60.1% |
| **No cards** | 18.5% | 32.6% | 21.3% | 39.8% | — |

## Decisions taken (all games of each player)

| player | pass | reroll | ladder_boost | shield | trap+1 | trap+2 | trap+3 | trap+4 | trap+5 | trap+6 |
|---|---|---|---|---|---|---|---|---|---|---|
| PPO | 74.1% | 6.6% | 6.6% | 4.6% | 0.0% | 0.0% | 0.0% | 0.0% | 0.4% | 7.6% |
| DQN | 72.5% | 7.6% | 7.2% | 4.3% | 0.7% | 0.2% | 0.3% | 0.6% | 6.4% | 0.3% |
| Heuristic | 84.0% | 4.1% | 5.4% | 2.5% | 0.0% | 0.0% | 0.8% | 3.2% | 0.0% | 0.0% |
| Random cards | 39.9% | 17.1% | 17.1% | 8.9% | 2.0% | 3.0% | 3.5% | 1.8% | 3.4% | 3.2% |
| No cards | 100.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
