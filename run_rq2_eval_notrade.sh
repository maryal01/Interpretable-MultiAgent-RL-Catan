#!/usr/bin/env bash
# RQ2 evaluation of the trading-OFF pilot runs (trained by run_mcts_notrade.sh), the same
# evaluation the trading-on pilots got from run_rq2_curriculum_pilot.sh:
#   - self-play baseline: results/rq2_long_notrade/runs/{none,shared,interleave}_s{0,1,2}
#   - win rate and final VP at iterations 0, 50, 100, 150, ~200 vs value,random,random and vs 3 value bots
#     (40 games, same game seeds), summaries, behaviour profiles, figures, comparison.txt
# for  results/rq2_pilot_notrade/ppo  and  results/rq2_pilot_notrade/sac.
#
# It reuses run_rq2_curriculum_pilot.sh unchanged. That script retrains any run without
# iter_0199.pt (and with --trading), so this wrapper first waits until all 18 runs are finished
# and refuses to start otherwise.
#
#   caffeinate -i -s ./run_rq2_eval_notrade.sh > results/rq2_eval_notrade.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")"
ROOT=${ROOT:-results/rq2_pilot_notrade}
SELFPLAY=${SELFPLAY:-results/rq2_long_notrade/runs}
WAIT=${WAIT:-1}            # 1 = wait for training to finish; 0 = fail if it has not
export PYTHONHASHSEED=0

expected=()
for algo in ppo sac; do for c in none shared interleave; do for s in 0 1 2; do
  expected+=("$ROOT/$algo/simple/runs/${c}_s$s/iter_0199.pt")
done; done; done
missing() { local n=0 f; for f in "${expected[@]}"; do [[ -f "$f" ]] || n=$((n + 1)); done; echo $n; }
while [[ $(missing) -gt 0 ]]; do
  [[ $WAIT == 1 ]] || { echo "$(missing) of 18 runs not finished; not starting" >&2; exit 1; }
  echo "$(date '+%F %T') waiting: $(missing) of 18 runs not finished"; sleep 600
done
# every run must have been trained with trading off
for f in "${expected[@]}"; do
  grep -q '"trading": false' "$(dirname "$f")/args.json" || { echo "$(dirname "$f") is not a trading-off run" >&2; exit 1; }
done

echo "$(date '+%F %T') == PPO"
ROOT=$ROOT/ppo SELFPLAY=$SELFPLAY REWARDS=simple ./run_rq2_curriculum_pilot.sh
echo "$(date '+%F %T') == SAC (reusing the PPO self-play baseline)"
baseline=$ROOT/ppo/selfplay/eval.csv    # set before the line below changes ROOT for the child
ROOT=$ROOT/sac SELFPLAY=$SELFPLAY REWARDS=simple BASELINE_FROM=$baseline ./run_rq2_curriculum_pilot.sh
echo "$(date '+%F %T') all done -> $ROOT/{ppo,sac}/comparison.txt"
