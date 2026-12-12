#!/usr/bin/env bash
# The MCTS experiment (results/mcts_eval) repeated with trading OFF.
#
# Training mirrors the trading-on pilots exactly (results/rq2_curriculum_pilot/simple for PPO,
# results/rq2_sac_pilot/simple for SAC); the only change is --no-trading:
#   simple reward, fixed bot curriculum random:2 (0-49) -> value:1 (50-99) -> value:2 (100-199),
#   200 iterations, 6000 frames/iteration, conditions none / shared / interleave x seeds 0-2.
# Then mcts_eval.py with the same settings as the trading-on run: agents 0 and 1, 10 games each,
# 0 / 16 / 64 simulations, depth 4, vs value,random,random. (mcts_eval reads trading from args.json.)
#
#   caffeinate -i -s ./run_mcts_notrade.sh > results/mcts_notrade.log 2>&1 &
# Re-running is safe: finished runs and evaluated (run, agent, sims) are skipped.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-../.venv/bin/python}
ROOT=${ROOT:-results/rq2_pilot_notrade}
JOBS=${JOBS:-9}
NICE=${NICE:-10}          # lower priority, so the running SAC self-play jobs keep their pace
WORKERS=${WORKERS:-8}
export PYTHONHASHSEED=0

exchange_args() {
  case "$1" in
    none)       echo "--exchange none" ;;
    shared)     echo "--exchange shared" ;;
    interleave) echo "--exchange interleave --central-iters 5 --decentral-iters 15 --central-weighting mean" ;;
  esac
}
COMMON="--no-trading --reward simple --curriculum random:2,value:1,value:2 --advance fixed --threshold 0.30 \
--min-stage-iters 20 --max-stage-iters 50 --iters 200 --frames 6000 --threads 1"

jobs_file=$(mktemp)
for algo in ppo sac; do
  if [[ $algo == ppo ]]; then train="train_rq2_curriculum.py"; extra=""
  else train="train_rq2_sac.py"; extra="--buffer 50000"; fi
  out="$ROOT/$algo/simple"
  mkdir -p "$out/runs" "$out/logs"
  for seed in 0 1 2; do
    for cond in none shared interleave; do
      name="${cond}_s${seed}"
      if [[ -f "$out/runs/$name/iter_0199.pt" ]]; then echo "skip $algo/$name (done)"; continue; fi
      rm -rf "$out/runs/$name"
      echo "nice -n $NICE $PY -W ignore $train $(exchange_args $cond) $COMMON $extra --seed $seed \
--out $out/runs/$name > $out/logs/$name.log 2>&1" >> "$jobs_file"
    done
  done
done
echo "$(date '+%F %T') starting $(wc -l < "$jobs_file" | tr -d ' ') training runs, $JOBS at a time"
tr '\n' '\0' < "$jobs_file" | xargs -0 -n1 -P "$JOBS" sh -c
rm -f "$jobs_file"
echo "$(date '+%F %T') training done"

nice -n $NICE $PY -W ignore mcts_eval.py --roots ppo=$ROOT/ppo sac=$ROOT/sac --arm simple \
  --conds none shared interleave --agents 0 1 --sims 0 16 64 --games 10 --workers $WORKERS \
  --out results/mcts_eval_notrade
echo "$(date '+%F %T') all done -> results/mcts_eval_notrade/summary.txt"
