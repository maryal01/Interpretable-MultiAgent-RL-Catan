#!/usr/bin/env bash
# diversity_euclid.py (unchanged) for the bot-curriculum pilots, trading off vs on, per algorithm:
#   PPO: results/rq2_pilot_notrade/ppo/simple  vs  results/rq2_curriculum_pilot/simple -> results/euclid_pilot/ppo
#   SAC: results/rq2_pilot_notrade/sac/simple  vs  results/rq2_sac_pilot/simple        -> results/euclid_pilot/sac
# Its speed figure uses the win rates vs 3 random bots, so this waits for run_speed_diversity.sh.
# The state banks are copied from results/rq2_long_euclid (same --states / --bank-seed, so identical states).
#
#   caffeinate -i -s ./run_euclid_pilot.sh > results/euclid_pilot.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-../.venv/bin/python}
OUT=${OUT:-results/euclid_pilot}
export PYTHONHASHSEED=0

until grep -q "all done" results/speed_diversity.log 2>/dev/null; do
  echo "$(date '+%F %T') waiting for run_speed_diversity.sh"; sleep 600
done
for algo in ppo sac; do
  mkdir -p "$OUT/$algo"
  for s in off on; do
    [[ -f "$OUT/$algo/state_bank_$s.npz" ]] || cp "results/rq2_long_euclid/state_bank_$s.npz" "$OUT/$algo/"
  done
done
$PY -W ignore diversity_euclid.py --off results/rq2_pilot_notrade/ppo/simple --on results/rq2_curriculum_pilot/simple \
    --strategies none shared interleave --every 10 --out "$OUT/ppo"
$PY -W ignore diversity_euclid.py --off results/rq2_pilot_notrade/sac/simple --on results/rq2_sac_pilot/simple \
    --strategies none shared interleave --every 10 --out "$OUT/sac"
echo "$(date '+%F %T') all done -> $OUT/{ppo,sac}/figures/1_action_distance.png"
