# Baseline policy

`baseline.pt` is the starting point for RQ1 / RQ2 runs (`train.py --resume` or `train_rq2.py --resume`). It holds
the four policy networks and the shared critic in train.py's format (no optimizer state), trained with no trading.

How it was made:
1. Imitation of the value bot, 60 DAgger rounds (`train_imitation_learning.py --rounds 60 --no-trading`).
2. PPO for 500 iterations against 1 value bot + 3 learners, starting from the imitation policy:
   `train.py --bots value --iters 500 --no-trading --lr 1e-4 --critic-warmup 50 --entropy 0 --bc-weight 0.2 --bc-decay 0.995`
   (KL penalty to the imitation policy, VPT-style, decaying each iteration after the critic warm-up).

Results (one agent vs 3 bots, seats rotating, greedy):

| Opponents | Games | Win | VP |
|---|---|---|---|
| 3 value bots | 400 | 14.5% | 4.80 ±0.19 |
| 3 victory_point bots | 400 | 92.0% | 7.86 |

Provisional: the 1 → 2 → 3 value-bot curriculum running now may replace it. Full results in `EVALUATION.md`.
