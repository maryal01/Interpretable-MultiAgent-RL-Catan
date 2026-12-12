#!/usr/bin/env bash
# "Speed vs diversity, with and without trading" (compare_trading.py's 3_tradeoff.png) for the
# bot-curriculum pilots, one figure per algorithm:
#   PPO: results/rq2_pilot_notrade/ppo/simple  vs  results/rq2_curriculum_pilot/simple
#   SAC: results/rq2_pilot_notrade/sac/simple  vs  results/rq2_sac_pilot/simple
#
# 1. evaluates every pilot run vs 3 random bots (the table compare_trading.py uses; the pilots were
#    only evaluated vs value,random,random and value) at iterations 0, 50, 100, 150, 199, 40 games,
#    appending "random" rows to each arm's eval.csv (rq2_eval.py skips what is already there).
#    Trading on: now. Trading off: after run_rq2_eval_notrade.sh has finished (it writes the same files).
# 2. speed_diversity_pilot.py -> results/speed_diversity_pilot/{ppo,sac}/figures/3_tradeoff.png
#
#   caffeinate -i -s ./run_speed_diversity.sh > results/speed_diversity.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-../.venv/bin/python}
WORKERS=${WORKERS:-4}
OUT=${OUT:-results/speed_diversity_pilot}
export PYTHONHASHSEED=0

evaluate() {   # arm folder
  $PY -W ignore rq2_eval.py eval "$1"/runs/{none,shared,interleave}_s* --every 50 --games 40 \
      --workers "$WORKERS" --opponent random --csv "$1/eval.csv"
}
echo "$(date '+%F %T') == trading on: evaluate vs 3 random bots"
evaluate results/rq2_curriculum_pilot/simple
evaluate results/rq2_sac_pilot/simple

# the exact last line of run_rq2_eval_notrade.sh (the pilot script it calls also prints "all done")
until grep -qF "all done -> results/rq2_pilot_notrade/{ppo,sac}/comparison.txt" results/rq2_eval_notrade.log 2>/dev/null; do
  echo "$(date '+%F %T') waiting for run_rq2_eval_notrade.sh"; sleep 600
done
echo "$(date '+%F %T') == trading off: evaluate vs 3 random bots"
evaluate results/rq2_pilot_notrade/ppo/simple
evaluate results/rq2_pilot_notrade/sac/simple

echo "$(date '+%F %T') == figures"
$PY -W ignore speed_diversity_pilot.py --off results/rq2_pilot_notrade/ppo/simple \
    --on results/rq2_curriculum_pilot/simple --out "$OUT/ppo"
$PY -W ignore speed_diversity_pilot.py --off results/rq2_pilot_notrade/sac/simple \
    --on results/rq2_sac_pilot/simple --out "$OUT/sac"
echo "$(date '+%F %T') all done -> $OUT/{ppo,sac}/figures/3_tradeoff.png"
