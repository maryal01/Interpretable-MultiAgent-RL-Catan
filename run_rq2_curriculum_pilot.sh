#!/usr/bin/env bash
# Pilot (~2.5-3 h on 10 cores) before the full run_rq2_curriculum.sh grid.
# Exchange conditions ONLY (default: none shared interleave) x three arms x 3 seeds, trading on:
#
#   selfplay  existing results/rq2_long_trading/runs/<condition>_s* (no training, only evaluated)
#   simple    bot curriculum, simple reward                       200 iterations
#   trade     bot curriculum, simple + trade-utility reward       200 iterations
#
#   none        4 independent policies, no exchange (baseline)
#   shared      one network for all 4 agents
#   interleave  15 independent iterations, then 5 with one averaged update (c5 d15 mean)
#
# The curriculum is FIXED, random:2 (iters 0-49) -> value:1 (50-99) -> value:2 (100-199), so every
# run meets the same opponents at the same iterations (with --advance winrate a faster run would
# reach the value bots sooner, confounding the comparison). It stops at value:2 so two learners
# share every table and the trade reward can matter.
#
# Every run is evaluated at iterations 0, 50, 100, 150, ~200 on the same game seeds against
#   value,random,random   1 value bot + 2 random bots (main table: win rates are not all 0)
#   value                 3 value bots (the real target; self-play scores 0 wins here)
#
#   caffeinate -i -s ./run_rq2_curriculum_pilot.sh > results/rq2_curriculum_pilot.log 2>&1 &
# Re-running is safe: finished runs and evaluations are skipped.
#
# Same design, starting from the imitation policy (imitate.py), reusing this baseline:
#   ROOT=results/rq2_imitation_rl BASELINE_FROM=results/rq2_curriculum_pilot/selfplay/eval.csv \
#   EXTRA="--init results/imitation/value_trading/iter_0001.pt --critic-warmup 10 --bc-anchor 1.0 --bc-anchor-iters 100" \
#   caffeinate -i -s ./run_rq2_curriculum_pilot.sh > results/rq2_imitation_rl.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-../.venv/bin/python}
ROOT=${ROOT:-results/rq2_curriculum_pilot}
ONLY=${ONLY:-"none shared interleave"}
SEEDS=${SEEDS:-"0 1 2"}
ITERS=${ITERS:-200}
STAGE=${STAGE:-50}                 # iterations in each of the first two stages
JOBS=${JOBS:-9}
THREADS=${THREADS:-1}
GAMES=${GAMES:-40}
EVAL_EVERY=${EVAL_EVERY:-50}
SELFPLAY=${SELFPLAY:-results/rq2_long_trading/runs}
EXTRA=${EXTRA:-""}                 # extra train_rq2_curriculum.py arguments for every run (e.g. --init ...)
BASELINE_FROM=${BASELINE_FROM:-""} # reuse another pilot's selfplay/eval.csv instead of re-evaluating
OPPS="value,random,random value"
export PYTHONHASHSEED=0
mkdir -p "$ROOT/selfplay"

# ---- 1. self-play baseline: evaluate the existing checkpoints of the same conditions
echo "$(date '+%F %T') == self-play baseline ($SELFPLAY)"
runs=()
for cond in $ONLY; do for seed in $SEEDS; do
  [[ -d "$SELFPLAY/${cond}_s$seed" ]] && runs+=("$SELFPLAY/${cond}_s$seed") || echo "missing $SELFPLAY/${cond}_s$seed"
done; done
if [[ -n "$BASELINE_FROM" && ! -f "$ROOT/selfplay/eval.csv" ]]; then
  cp "$BASELINE_FROM" "$ROOT/selfplay/eval.csv"; echo "reusing $BASELINE_FROM"
fi
for opp in $OPPS; do
  $PY rq2_eval.py eval ${runs[@]+"${runs[@]}"} --every "$EVAL_EVERY" --games "$GAMES" \
      --workers 8 --opponent "$opp" --csv "$ROOT/selfplay/eval.csv"
done

# ---- 2. curriculum arms: simple vs simple_trade
echo "$(date '+%F %T') == curriculum pilot: $ONLY"
ROOT=$ROOT ONLY="$ONLY" SEEDS="$SEEDS" ITERS=$ITERS JOBS=$JOBS THREADS=$THREADS EXTRA="$EXTRA" \
CURRICULUM="random:2,value:1,value:2" ADVANCE=fixed MAX_STAGE=$STAGE \
EVAL_OPPS="$OPPS" EVAL_EVERY=$EVAL_EVERY EVAL_GAMES=$GAMES EVAL_WORKERS=8 PROFILE_GAMES=50 \
  ./run_rq2_curriculum.sh

# ---- 3. one table: condition x arm
echo "$(date '+%F %T') == comparison"
$PY - "$ROOT" "$ITERS" "$EVAL_EVERY" $ONLY <<'EOF' | tee "$ROOT/comparison.txt"
import csv, json, re, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

root, iters, every, conds = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4:]
arms = ("selfplay", "simple", "trade")
last = iters - 1
ITS = [-1] + list(range(0, iters, every)) + [iters]
snap = lambda it: iters if it == last else it      # curriculum runs end at iters-1, self-play has iters
cond_of = lambda run: re.sub(r"_s\d+$", "", run)

def load(arm):
    rows = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))   # (cond, opp, metric) -> it -> run -> vals
    path = root / arm / "eval.csv"
    if path.exists():
        for r in csv.DictReader(open(path)):
            for metric in ("final_vp", "win_rate"):
                if r.get(metric) not in (None, ""):
                    rows[(cond_of(r["run"]), r["opponent"], metric)][snap(int(r["iteration"]))][r["run"]].append(float(r[metric]))
    return rows

data = {arm: load(arm) for arm in arms}

def cell(per_run):
    runs = [np.mean(v) for v in per_run.values()]
    if not runs:
        return f"{'-':>14}"
    m = np.mean(runs)
    if len(runs) < 2:
        return f"{m:>14.2f}"
    return f"{m:>8.2f} ± {1.96 * np.std(runs, ddof=1) / np.sqrt(len(runs)):.2f}"

for opp in ("value,random,random", "value"):
    for metric in ("final_vp", "win_rate"):
        print(f"\n{metric} vs {opp}   (mean of 4 agents, averaged over seeds; ± = 95% CI over seeds)")
        print(f"{'condition':<12}{'arm':<10}" + "".join(f"{('init' if i < 0 else i):>14}" for i in ITS))
        for cond in conds:
            for arm in arms:
                per = data[arm].get((cond, opp, metric), {})
                print(f"{cond:<12}{arm:<10}" + "".join(cell(per.get(i, {})) for i in ITS))
            print()

print("training-time results per curriculum stage (summed over seeds)")
print(f"{'condition':<12}{'arm':<8}{'stage':<10}{'win vs bots':>12}{'offers/game':>13}{'trades/game':>13}{'js_div':>9}")
for cond in conds:
    for arm in ("simple", "trade"):
        by = defaultdict(lambda: np.zeros(6))
        for log in (root / arm / "runs").glob(f"{cond}_s*/log.jsonl"):
            for l in open(log):
                r = json.loads(l)
                by[f"{r['bot']}:{r['n_bots']}"] += [sum(r["learner_wins"]), sum(r["learner_games"]),
                                                   r["offers"], r["trades"], r["js_diversity"], 1]
        for stage, (w, sg, o, t, js, n) in by.items():
            games = sg / (4 - int(stage.split(":")[1]))     # seat-games / learners per game
            print(f"{cond:<12}{arm:<8}{stage:<10}{(w / sg if sg else float('nan')):>12.3f}"
                  f"{(o / games if games else 0):>13.1f}{(t / games if games else 0):>13.1f}{js / n:>9.4f}")
EOF
echo "$(date '+%F %T') all done -> $ROOT/comparison.txt"
