#!/usr/bin/env bash
# RQ2 with a bot curriculum (train_rq2_curriculum.py): learners train against
# random -> value bots, trading on, with and without the utility-based trade reward.
#
#   caffeinate -i -s ./run_rq2_curriculum.sh > results/rq2_curriculum.log 2>&1 &
#
# Two settings, each a full RQ2 folder (runs, eval, summary, profiles, figures):
#   results/rq2_curriculum/simple/   reward = simple        (baseline)
#   results/rq2_curriculum/trade/    reward = simple_trade  (+ trade utility bonus)
# Evaluated (win rate and final VP) against each table in EVAL_OPPS: 3 value bots, 1 value + 2 random, 3 random.
#
# Knobs (environment variables):
#   ONLY="none interleave"   exchange conditions to run (any of: none shared blend distill interleave)
#   SEEDS="0 1 2"  ITERS=500  JOBS=6  THREADS=2
#   CURRICULUM="random:2,value:1,value:2,value:3"  ADVANCE=winrate  THRESHOLD=0.30
#   MIN_STAGE=20  MAX_STAGE=100  TRADE_WEIGHT=0.05  EVAL_GAMES=40  EVAL_EVERY=20
#   EVAL_OPPS="value value,random,random random"   (one bot for all seats, or one per seat)
#   EXTRA="--init results/imitation/value_trading/iter_0001.pt --critic-warmup 10 --bc-anchor 1.0"
# Re-running is safe: finished runs, evaluations and profiles are skipped.
set -euo pipefail
cd "$(dirname "$0")"

PY=${PY:-../.venv/bin/python}
TRAIN=${TRAIN:-train_rq2_curriculum.py}   # or train_rq2_sac.py (independent SAC)
REWARDS=${REWARDS:-"simple trade"}        # which reward settings to run
SEEDS=${SEEDS:-"0 1 2"}
ONLY=${ONLY:-"none interleave"}
ITERS=${ITERS:-500}
JOBS=${JOBS:-6}
THREADS=${THREADS:-2}
CURRICULUM=${CURRICULUM:-"random:2,value:1,value:2,value:3"}
ADVANCE=${ADVANCE:-winrate}
THRESHOLD=${THRESHOLD:-0.30}
MIN_STAGE=${MIN_STAGE:-20}
MAX_STAGE=${MAX_STAGE:-100}
TRADE_WEIGHT=${TRADE_WEIGHT:-0.05}
EXTRA=${EXTRA:-""}   # extra train_rq2_curriculum.py arguments, e.g. "--init ... --critic-warmup 10"
EVAL_OPPS=${EVAL_OPPS:-"value value,random,random random"}   # opponent tables; the first is the main one
EVAL_OPP=${EVAL_OPPS%% *}
EVAL_EVERY=${EVAL_EVERY:-20}
EVAL_GAMES=${EVAL_GAMES:-40}
EVAL_WORKERS=${EVAL_WORKERS:-4}
PROFILE_GAMES=${PROFILE_GAMES:-100}
ROOT=${ROOT:-results/rq2_curriculum}
export PYTHONHASHSEED=0   # Catanatron's move order depends on string hashing

exchange_args() {   # same settings as run_rq2.sh (macOS bash 3.2 has no associative arrays)
  case "$1" in
    none)       echo "--exchange none" ;;
    shared)     echo "--exchange shared" ;;
    blend)      echo "--exchange blend --every 10 --alpha 0.3" ;;
    distill)    echo "--exchange distill --every 10 --beta 1.0 --distill-epochs 2" ;;
    interleave) echo "--exchange interleave --central-iters 5 --decentral-iters 15 --central-weighting mean" ;;
    *) echo "unknown condition $1" >&2; exit 1 ;;
  esac
}
# setting name | reward arguments
SETTINGS=(
  "simple|--reward simple"
  "trade|--reward simple_trade --trade-weight $TRADE_WEIGHT"
)
COMMON="--trading --curriculum $CURRICULUM --advance $ADVANCE --threshold $THRESHOLD \
--min-stage-iters $MIN_STAGE --max-stage-iters $MAX_STAGE --iters $ITERS --threads $THREADS $EXTRA"

# ---- 1. training (both settings in one job pool)
last=$(printf "iter_%04d.pt" $((ITERS - 1)))
jobs_file=$(mktemp)
for s in "${SETTINGS[@]}"; do
  setting="${s%%|*}"; reward="${s#*|}"; OUT="$ROOT/$setting"
  [[ " $REWARDS " == *" $setting "* ]] || continue
  mkdir -p "$OUT/runs" "$OUT/logs" "$OUT/profiles"
  for seed in $SEEDS; do
    for cond in $ONLY; do
      ex=$(exchange_args "$cond")
      name="${cond}_s${seed}"
      if [[ -f "$OUT/runs/$name/$last" ]]; then echo "skip $setting/$name (done)"; continue; fi
      rm -rf "$OUT/runs/$name"
      echo "$PY $TRAIN $ex $reward $COMMON --seed $seed --out $OUT/runs/$name > $OUT/logs/$name.log 2>&1" >> "$jobs_file"
    done
  done
done
echo "$(date '+%F %T') starting $(wc -l < "$jobs_file" | tr -d ' ') training runs, $JOBS at a time"
tr '\n' '\0' < "$jobs_file" | xargs -0 -n1 -P "$JOBS" sh -c
rm -f "$jobs_file"
echo "$(date '+%F %T') training done"

for s in "${SETTINGS[@]}"; do
  setting="${s%%|*}"; OUT="$ROOT/$setting"
  [[ " $REWARDS " == *" $setting "* ]] || continue
  echo "$(date '+%F %T') == $setting: evaluation"
  # ---- 2. win rate and final VP per checkpoint against each opponent table
  for opp in $EVAL_OPPS; do
    tag=${opp//,/_}
    $PY rq2_eval.py eval "$OUT"/runs/* --every "$EVAL_EVERY" --games "$EVAL_GAMES" --workers "$EVAL_WORKERS" \
        --opponent "$opp" --csv "$OUT/eval.csv"
    for metric in win_rate final_vp; do
      $PY rq2_eval.py summary --csv "$OUT/eval.csv" --runs-dir "$OUT/runs" --opponent "$opp" --metric "$metric" \
          --threshold 0.25 --out "$OUT/curves_${tag}_$metric.csv" | tee "$OUT/summary_${tag}_$metric.txt"
    done
  done

  # ---- 3. behaviour profiles of the final checkpoints (incl. trade quality)
  jobs_file=$(mktemp)
  for d in "$OUT"/runs/*_s*; do
    name=$(basename "$d")
    [[ -f "$d/$last" && ! -f "$OUT/profiles/$name.json" ]] || continue
    echo "$PY profile_policies.py $d/$last --games $PROFILE_GAMES --json $OUT/profiles/$name.json > $OUT/profiles/$name.txt 2>&1" >> "$jobs_file"
  done
  tr '\n' '\0' < "$jobs_file" | xargs -0 -n1 -P 4 sh -c
  rm -f "$jobs_file"

  # ---- 4. figures (win rate vs the target bots)
  $PY plot_rq2.py --dir "$OUT" --opponent "$EVAL_OPP" --threshold 0.25
done

# ---- 5. side by side: does the trade reward help against value bots?
echo
for opp in $EVAL_OPPS; do
  for metric in win_rate final_vp; do
    echo "== $metric vs $opp: simple reward vs trade-utility reward"
    for s in "${SETTINGS[@]}"; do
      setting="${s%%|*}"
      [[ " $REWARDS " == *" $setting "* ]] || continue
      echo "-- $setting"; sed -n '3,20p' "$ROOT/$setting/summary_${opp//,/_}_$metric.txt" | sed '/^$/q'
    done
  done
done
echo "$(date '+%F %T') all done"
