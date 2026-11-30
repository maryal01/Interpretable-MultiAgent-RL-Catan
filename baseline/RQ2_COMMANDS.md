# RQ2 runs from the baseline

RQ2: do agents learn faster when they periodically exchange successful strategies but keep distinct policies?

Every condition starts from the same trained policy and critic (`baseline/baseline.pt`), so differences in learning
speed come from the exchange alone. Run the commands from the repository root.

```bash
B=baseline/baseline.pt
```

One run per condition, all with the same seed, iterations and frames:

```bash
PYTHONHASHSEED=0 python train_rq2.py --exchange none --resume $B --lr 1e-4 --seed 0 --out results/rq2/runs/none_s0
```

```bash
PYTHONHASHSEED=0 python train_rq2.py --exchange shared --resume $B --lr 1e-4 --seed 0 --out results/rq2/runs/shared_s0
```

```bash
PYTHONHASHSEED=0 python train_rq2.py --exchange blend --every 10 --alpha 0.3 --resume $B --lr 1e-4 --seed 0 --out results/rq2/runs/blend_s0
```

```bash
PYTHONHASHSEED=0 python train_rq2.py --exchange distill --every 10 --beta 1.0 --resume $B --lr 1e-4 --seed 0 --out results/rq2/runs/distill_s0
```

```bash
PYTHONHASHSEED=0 python train_rq2.py --exchange interleave --central-iters 5 --decentral-iters 15 --resume $B --lr 1e-4 --seed 0 --out results/rq2/runs/interleave_s0
```

For a second seed, change `--seed 0` and `_s0` to `--seed 1` and `_s1`.

To run from the stronger `baseline_new.pt` instead, set `B=baseline/baseline_new.pt` and use other `--out` folders
(e.g. `results/rq2/runs_new/none_s0`); nothing else changes, because `train_rq2.py` reads the spot settings from the
checkpoint. `runeval.py` reads the spot settings from those checkpoints too.

## With trading, from `baseline_new.pt`

`--trading` widens the no-trading baseline to the trade inputs and actions (the policy acts exactly as before outside
a trade; new trade actions start at `--new-action-bias`, default -5). The trade rewards and `--own-move-decay` are
the settings that gave the best trades in our `train.py` runs:

```bash
B=baseline/baseline_new.pt
T="--trading --trade-weight 0.02 --trade-need-weight 0.05 --own-move-decay --resume $B --lr 1e-4 --seed 0"
```

```bash
PYTHONHASHSEED=0 python train_rq2.py --exchange none $T --out results/rq2/trade_new/none_s0
```

For the other conditions, change `--exchange` (with its options as above) and the `--out` folder. Evaluate with
`runeval.py --trading`. The trade rewards change the reward, so compare these runs with each other, not with the
no-trading grid.

## Notes

- **What each condition does:** see the docstring at the top of `train_rq2.py`. `none` is the control: independent
  policies, no exchange.
- **`PYTHONHASHSEED=0`** makes games reproducible (Catanatron's move order depends on Python's string hashing).
- **Defaults:** 200 iterations of 6,000 frames each (`--iters`, `--frames`), a checkpoint every 10 iterations
  (`--save-every`), no trading (the baseline was trained without trading, so keep it off).
- **Time:** about 25 s per iteration on one CPU core, so roughly 1.5 h per run. Runs can go in parallel, one per core.
- **`--lr 1e-4`:** a trained policy loses ground at the default 3e-4. `train_rq2.py` has no KL penalty, so expect
  some early dip even at 1e-4. All conditions start from the same point, so the comparison stays fair.
- **`shared`** starts from agent 0's weights (four different networks can't be averaged into one working policy).
- **Measuring learning speed:** evaluate each run's checkpoints against fixed bots (e.g. win rate and VP against 3
  value bots), not with the self-play reward in `log.jsonl`. `log.jsonl` also logs how different the four policies
  are (`js_diversity`, `param_dist`), which shows whether they stay distinct.
- **The baseline itself** (how it was made, its results): `baseline/README.md`.
