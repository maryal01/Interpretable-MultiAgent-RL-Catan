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
| 3 value bots | 2000 | 13.3% | 4.67 ±0.08 |
| 3 value bots | 400 | 14.5% | 4.80 ±0.19 |
| 3 victory_point bots | 400 | 92.0% | 7.86 |

The 2000-game result is the reliable one (the 400-game run drew above average). For comparison over 2000 games:
the same run with `--own-move-decay` 4.68 ±0.09, curriculum stage 1 (2000 PPO iterations vs 1 value bot, from a
300-round imitation) 4.72 ±0.08: statistically the same.

Full results in `EVALUATION.md`.

# Stronger baseline: `baseline_new.pt`

Same recipe as `baseline.pt`, plus two changes that fix where settlements go at the start, and a longer PPO stage:
- **Spot head** (`--spot-features --spot-head`): the agent sees what each of the 54 spots produces, and one small
  network shared by all spots scores each "settle here" move.
- **Setup weight** (`--setup-weight 10`): in imitation, the starting placements count 10 times as much in the loss.

Neither change helped alone; together the agent picks the value bot's starting settlement 70% of the time (36%
before) and starts with 4.50 resource types (3.75 before, value bots 4.72).

How it was made (no trading):
1. `train_imitation_learning.py --rounds 60 --no-trading --seed 0 --setup-weight 10 --spot-features --spot-head`
2. `train.py --seed 1 --bots value --iters 500 --no-trading --lr 1e-4 --critic-warmup 50 --entropy 0 --bc-weight 0.2
   --bc-decay 0.995 --spot-features --spot-head --own-move-decay --resume <imitation iter_0059.pt>`
3. 500 more PPO iterations, same settings but no critic warm-up: `train.py --seed 1 --bots value --iters 500
   --no-trading --lr 1e-4 --critic-warmup 0 --entropy 0 --bc-weight 0.2 --bc-decay 0.995 --spot-features --spot-head
   --own-move-decay --resume <step 2 iter_0499.pt>` (the learning rate starts over and the KL penalty now pulls
   toward the step-2 policy).

Results vs 3 value bots, 2000 games, every checkpoint on the same games (so differences are paired):

| Checkpoint | Games 0-1999: VP / win | Games 2000-3999: VP / win |
|---|---|---|
| `baseline_new.pt` (step 3, seed 1) | 5.21 / 19.7% | 5.24 / 20.8% |
| step 3, seed 0 | 5.17 / 20.2% | 5.23 / 19.8% |
| step 2 only, seed 1 | 5.06 / 18.3% | 5.10 / 18.9% |
| step 2 only, seed 0 | 5.03 / 18.1% | 5.05 / 17.5% |
| `baseline.pt` | 4.71 / 13.2% | 4.60 / 11.3% |

`baseline_new.pt` minus `baseline.pt`: +0.50 ±0.11 VP and +6.6 points of win rate on games 0-1999, +0.65 ±0.11 VP
and +9.4 points on games 2000-3999. Step 3 adds +0.14 ±0.08 VP over step 2 on both seeds and both game sets (+0.18 for
seed 0 on games 2000-3999); games 2000-3999 were not used to pick anything. It still starts with 4.50 resource types.
After step 2, the seed-0 run won 96.5% of 400 games against 3 victory_point bots. Numbers from different game sets
(like 4.67 above) are not comparable with these.

Using it: no extra flags. `train.py --resume baseline/baseline_new.pt`, `train_rq2.py --resume
baseline/baseline_new.pt` (every exchange condition, see `RQ2_COMMANDS.md`) and `runeval.py baseline/baseline_new.pt`
read the spot settings from the checkpoint. Add `--own-move-decay` to `train.py` to train as it was trained. In
`train_rq2.py` the exchanges include each agent's spot scorer, and `shared` uses one scorer for all.
