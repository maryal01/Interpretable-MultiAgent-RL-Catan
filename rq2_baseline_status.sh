#!/usr/bin/env bash
# Status of the aces_rq2_baseline.slurm grid: per setting, which runs are finished, running
# (or stopped) and not started, with the latest iteration of the unfinished ones.
#
#     bash rq2_baseline_status.sh            # summary per setting + unfinished runs
#     bash rq2_baseline_status.sh -v         # also list finished runs
#
# Settings map to array tasks: 0 notrade_initial, 1 notrade_simple, 2 trade_initial,
# 3 trade_simple, 4 trade_simple_trade.
OUT=${OUT:-results/rq2_baseline}
ITERS=${ITERS:-200}
VERBOSE=${1:-}
SETTINGS=(notrade_initial notrade_simple trade_initial trade_simple trade_simple_trade)
STRATEGIES=(none shared blend distill interleave interleave_wins interleave_c2 interleave_c10)
SEEDS=(0 1 2)
last=$(printf "iter_%04d.pt" $(( ITERS - 1 )))

total_done=0
for t in "${!SETTINGS[@]}"; do
  s=${SETTINGS[$t]}
  done_n=0 run_n=0 todo_n=0 lines=()
  for st in "${STRATEGIES[@]}"; do
    for sd in "${SEEDS[@]}"; do
      d=$OUT/$s/runs/${st}_s$sd
      if [[ -f $d/$last ]]; then
        done_n=$(( done_n + 1 ))
        [[ $VERBOSE == -v ]] && lines+=("    done      ${st}_s$sd")
      elif [[ -d $d ]]; then
        run_n=$(( run_n + 1 ))
        n=$(ls "$d" 2>/dev/null | grep -c '^iter_[0-9]*\.pt$')
        latest=$(ls "$d" 2>/dev/null | grep '^iter_[0-9]*\.pt$' | sort | tail -1)
        age=""
        if [[ -f $d/train.log ]]; then
          mins=$(( ( $(date +%s) - $(stat -c %Y "$d/train.log" 2>/dev/null || stat -f %m "$d/train.log") ) / 60 ))
          age="log updated ${mins} min ago"
          (( mins > 15 )) && age="$age  <- stalled or stopped?"
        fi
        lines+=("    running   ${st}_s$sd  latest ${latest:-none} ($n checkpoints)  $age")
      else
        todo_n=$(( todo_n + 1 ))
        lines+=("    not run   ${st}_s$sd")
      fi
    done
  done
  total_done=$(( total_done + done_n ))
  printf "task %d  %-20s done %2d | running/stopped %2d | not started %2d\n" "$t" "$s" "$done_n" "$run_n" "$todo_n"
  (( done_n + run_n == 0 )) && continue          # whole setting not started: no need to list its runs
  for l in "${lines[@]}"; do echo "$l"; done
done
echo "total finished: $total_done / $(( ${#SETTINGS[@]} * ${#STRATEGIES[@]} * ${#SEEDS[@]} ))"
if command -v squeue >/dev/null; then
  echo; echo "your jobs in the queue:"
  squeue -u "$USER" -n rq2_baseline -o "  %.12i %.10T %.10M %.10l %R" 2>/dev/null
fi
