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

Same recipe as `baseline.pt`, plus two changes that fix where settlements go at the start, and a much longer PPO stage
(updated 2026-12-02: now seed 0 after 6 PPO blocks; the previous version, seed 1 after 2 blocks, scored 5.21 / 5.24):
- **Spot head** (`--spot-features --spot-head`): the agent sees what each of the 54 spots produces, and one small
  network shared by all spots scores each "settle here" move.
- **Setup weight** (`--setup-weight 10`): in imitation, the starting placements count 10 times as much in the loss.

Neither change helped alone; together the agent picks the value bot's starting settlement 70% of the time (36%
before) and starts with 4.50 resource types (3.75 before, value bots 4.72).

How it was made (no trading):
1. `train_imitation_learning.py --rounds 60 --no-trading --seed 0 --setup-weight 10 --spot-features --spot-head`
2. `train.py --seed 0 --bots value --iters 500 --no-trading --lr 1e-4 --critic-warmup 50 --entropy 0 --bc-weight 0.2
   --bc-decay 0.995 --spot-features --spot-head --own-move-decay --resume <imitation iter_0059.pt>`
3. Five more 500-iteration blocks, each resuming the previous block's final, same settings but no critic warm-up:
   `train.py --seed 0 --bots value --iters 500 --no-trading --lr 1e-4 --critic-warmup 0 --entropy 0 --bc-weight 0.2
   --bc-decay 0.995 --spot-features --spot-head --own-move-decay --resume <previous block iter_0499.pt>` (each block
   restarts the learning rate, and the KL penalty pulls toward that block's start policy). `baseline_new.pt` is the
   final of block 6 (`spothead_notrade_stage1ext5_s0`). Blocks 2-5 each gained +0.09 to +0.16 VP (paired, z > 3);
   block 6 gained +0.05 (z 1.7), so 1-bot training has about leveled off.

Results vs 3 value bots, 2000 games, every checkpoint on the same games (so differences are paired):

| Checkpoint | Games 0-1999: VP / win | Games 2000-3999: VP / win |
|---|---|---|
| `baseline_new.pt` (seed 0, block 6) | 5.59 / 27.0% | 5.60 / 28.5% |
| seed 0, block 5 | 5.57 / 27.3% | 5.52 / 26.5% |
| seed 0, block 3 | 5.34 / 22.8% | 5.32 / 22.3% |
| previous `baseline_new.pt` (seed 1, block 2) | 5.21 / 19.7% | 5.24 / 20.8% |
| seed 0, block 2 | 5.17 / 20.2% | 5.23 / 19.8% |
| step 2 only, seed 1 | 5.06 / 18.3% | 5.10 / 18.9% |
| step 2 only, seed 0 | 5.03 / 18.1% | 5.05 / 17.5% |
| `baseline.pt` | 4.71 / 13.2% | 4.60 / 11.3% |

`baseline_new.pt` beats `baseline.pt` by about 0.9-1.0 VP and wins 27-28% of games against 3 value bots, above the
25% of an equal player. It was picked as the best mean over all 4000 games among the finished blocks, so its own
numbers are slightly optimistic; differences under ~0.08 VP are noise. It still starts with 4.50 resource types.
After step 2, the seed-0 run won 96.5% of 400 games against 3 victory_point bots. Numbers from different game sets
(like 4.67 above) are not comparable with these.

Using it: no extra flags. `train.py --resume baseline/baseline_new.pt`, `train_rq2.py --resume
baseline/baseline_new.pt` (every exchange condition, see `RQ2_COMMANDS.md`) and `runeval.py baseline/baseline_new.pt`
read the spot settings from the checkpoint. Add `--own-move-decay` to `train.py` to train as it was trained. In
`train_rq2.py` the exchanges include each agent's spot scorer, and `shared` uses one scorer for all.
