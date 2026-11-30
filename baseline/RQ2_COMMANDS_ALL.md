# RQ2 runs from the baseline: all strategies, rewards and trading settings

RQ2: do agents learn faster when they periodically exchange successful strategies but keep distinct policies?

This extends `RQ2_COMMANDS.md` with runs that have player trading on and with every reward function in `rewardfn.py`.
Every run starts from the same trained policy and critic (`baseline/baseline.pt`), so differences in learning speed
come from the exchange strategy, the reward and trading alone. Run the commands from the repository root.

```bash
B=baseline/baseline.pt
```

## The grid

8 strategies × 5 settings × 3 seeds = 120 runs, 200 iterations of 6,000 frames each.

| Setting | Flags | Output folder |
|---|---|---|
| no trading, `initial` reward | `--no-trading --reward initial` | `results/rq2_baseline/notrade_initial/runs/` |
| no trading, `simple` reward | `--no-trading --reward simple` | `results/rq2_baseline/notrade_simple/runs/` |
| trading, `initial` reward | `--trading --reward initial` | `results/rq2_baseline/trade_initial/runs/` |
| trading, `simple` reward | `--trading --reward simple` | `results/rq2_baseline/trade_simple/runs/` |
| trading, `simple_trade` reward | `--trading --reward simple_trade` | `results/rq2_baseline/trade_simple_trade/runs/` |

| Strategy | Flags |
|---|---|
| `none` | `--exchange none` |
| `shared` | `--exchange shared` |
| `blend` | `--exchange blend --every 10 --alpha 0.3` |
| `distill` | `--exchange distill --every 10 --beta 1.0` |
| `interleave` | `--exchange interleave --central-iters 5 --decentral-iters 15` |
| `interleave_wins` | `--exchange interleave --central-iters 5 --decentral-iters 15 --central-weighting wins` |
| `interleave_c2` | `--exchange interleave --central-iters 2 --decentral-iters 18` |
| `interleave_c10` | `--exchange interleave --central-iters 10 --decentral-iters 10` |

One run is the strategy flags plus the setting flags, for example:

```bash
PYTHONHASHSEED=0 python train_rq2.py --exchange none --trading --reward simple_trade --resume $B --lr 1e-4 --seed 0 --out results/rq2_baseline/trade_simple_trade/runs/none_s0
```

```bash
PYTHONHASHSEED=0 python train_rq2.py --exchange interleave --central-iters 10 --decentral-iters 10 --no-trading --reward simple --resume $B --lr 1e-4 --seed 0 --out results/rq2_baseline/notrade_simple/runs/interleave_c10_s0
```

For other seeds, change `--seed 0` and `_s0` to `--seed 1` / `_s1` and `--seed 2` / `_s2`. All 120 commands are written
out in `RQ2_ALL_COMMANDS.txt` (regenerate with `bash aces_rq2_baseline.slurm list`).

## Running on TAMU ACES

`aces_rq2_baseline.slurm` runs the whole grid as a job array, one run per task (2 cores, 6 GB, 6 h limit). All tasks
run at the same time, so the grid takes about as long as one run (about 1.5 h at 25 s per iteration; trading runs
somewhat longer).

```bash
bash aces_setup.sh                          # once: Python environment in $SCRATCH/venvs/catan
sbatch aces_rq2_baseline.slurm              # all 120 runs
sbatch --array=5,17 aces_rq2_baseline.slurm # only some tasks; finished runs are skipped
```

Use another Python with `sbatch --export=ALL,PYTHON=/path/to/python aces_rq2_baseline.slurm`.

## Notes

- **Rewards** (`rewardfn.py`): `initial` = victory-point changes plus win/loss. `simple` = the same with victory points
  counted rule by rule and a penalty when the game hits the turn limit. `simple_trade` = `simple` plus a bonus for
  trades that improve the trader's hand (`TradeUtilityReward`).
- **`simple_trade` only runs with trading on.** Without trading no trade ever completes, so it would be identical to
  `simple`.
- **Trading from a no-trading baseline.** The baseline was trained without trading (370 actions, 1002 observation
  features); a trading game has 416 actions and 1023 features. With `--trading`, `train_rq2.py` widens the baseline:
  every trained weight is kept, the new trade features start with zero weight (outside a trade the policy and critic
  behave exactly like the baseline), and the new trade actions start with a low logit (`--new-action-bias`, default
  -5), so the agents offer a trade about 26% of the time when they can (-8 gives about 7%). At 0, untrained offers would take about 72% of
  the probability and swamp the trained policy.
- **`--lr 1e-4`:** a trained policy loses ground at the default 3e-4. `train_rq2.py` has no KL penalty, so expect some
  early dip even at 1e-4. All runs start from the same point, so the comparison stays fair.
- **`shared`** starts from agent 0's weights (four different networks can't be averaged into one working policy).
- **`PYTHONHASHSEED=0`** makes games reproducible (Catanatron's move order depends on Python's string hashing).
- **Measuring learning speed:** evaluate each run's checkpoints against fixed bots (e.g. win rate and VP against 3
  value bots), not with the self-play reward in `log.jsonl`. `log.jsonl` also logs how different the four policies are
  (`js_diversity`, `param_dist`), which shows whether they stay distinct.
- **What each strategy does:** see the docstring at the top of `train_rq2.py`.
