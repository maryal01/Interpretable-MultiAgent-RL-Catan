#!/bin/bash
#SBATCH --job-name=rq2_baseline
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --array=0-4
#SBATCH --output=slurm-%x-%A_%a.out
#SBATCH --error=slurm-%x-%A_%a.err
#
# RQ2 from the baseline (baseline/baseline.pt): every exchange strategy x every
# trading/reward setting x 3 seeds = 8 x 5 x 3 = 120 training runs.
#
# ACES limits how many jobs a user can submit (QOSMaxSubmitJobPerUserLimit), and every
# array task counts, so runs are packed: 5 array tasks (one per setting), each running its
# 24 runs at the same time with 2 threads each on 48 cores. One run is 200 iterations x
# 6,000 frames, about 2 h, so the grid finishes within the 6 h limit once the tasks start.
#
# Submit from the repository root (on the cleanup branch, with baseline/baseline.pt present):
#     sbatch --account=<your_project> aces_rq2_baseline.slurm        (projects: `myproject`)
# Print every run's command without running anything:
#     bash aces_rq2_baseline.slurm list
# Re-submit one setting (task 0-4, see SETTINGS below); finished runs are skipped and
# unfinished ones restart from scratch:
#     sbatch --account=<your_project> --array=3 aces_rq2_baseline.slurm
#
# Settings (trading:reward, rewards from rewardfn.py); array task = position in this list:
#   0 notrade:initial  1 notrade:simple                          trading off, as the baseline
#   2 trade:initial    3 trade:simple    4 trade:simple_trade    player trading on
# simple_trade (trade-utility bonus) only runs with trading on: without trading no trade
# completes, so it would equal simple. The baseline has no trade actions; train_rq2.py widens
# it for trading runs (trained weights unchanged, new trade actions start at
# --new-action-bias, default -5: offers ~26% of the time when legal).
#
# Each run's output goes to <run dir>/train.log; this job's .out file lists the runs and
# whether each finished. Override with --export=ALL,NAME=value: PYTHON (interpreter),
# OUT (output root), ITERS (default 200), BASELINE (default baseline/baseline.pt),
# THREADS (per run, default 2), MODULES (default "GCCcore/13.2.0 Python/3.11.5").

set -euo pipefail

SETTINGS=(notrade:initial notrade:simple trade:initial trade:simple trade:simple_trade)
STRATEGIES=(none shared blend distill interleave interleave_wins interleave_c2 interleave_c10)
SEEDS=(0 1 2)

strategy_args() {
  case "$1" in
    none)            echo "--exchange none" ;;
    shared)          echo "--exchange shared" ;;
    blend)           echo "--exchange blend --every 10 --alpha 0.3" ;;
    distill)         echo "--exchange distill --every 10 --beta 1.0" ;;
    interleave)      echo "--exchange interleave --central-iters 5 --decentral-iters 15" ;;
    interleave_wins) echo "--exchange interleave --central-iters 5 --decentral-iters 15 --central-weighting wins" ;;
    interleave_c2)   echo "--exchange interleave --central-iters 2 --decentral-iters 18" ;;
    interleave_c10)  echo "--exchange interleave --central-iters 10 --decentral-iters 10" ;;
  esac
}

PER_SETTING=$(( ${#STRATEGIES[@]} * ${#SEEDS[@]} ))          # 24 runs per array task
N_RUNS=$(( ${#SETTINGS[@]} * PER_SETTING ))                  # 120
PYTHON=${PYTHON:-${SCRATCH:-$HOME}/venvs/catan/bin/python}
OUT=${OUT:-results/rq2_baseline}
ITERS=${ITERS:-200}
BASELINE=${BASELINE:-baseline/baseline.pt}
THREADS=${THREADS:-2}

# run id -> (setting, strategy, seed); seed varies fastest, setting slowest
run() {
  local id=$1 ns=${#SEEDS[@]} nst=${#STRATEGIES[@]}
  SEED=${SEEDS[$(( id % ns ))]}
  STRATEGY=${STRATEGIES[$(( id / ns % nst ))]}
  SETTING=${SETTINGS[$(( id / (ns * nst) ))]}
  TRADING=${SETTING%%:*}; REWARD=${SETTING#*:}
  if [[ $TRADING == trade ]]; then TRADE_FLAG=--trading; else TRADE_FLAG=--no-trading; fi
  RUN_DIR=$OUT/${TRADING}_$REWARD/runs/${STRATEGY}_s$SEED
  ARGS="$(strategy_args "$STRATEGY") $TRADE_FLAG --reward $REWARD --resume $BASELINE --lr 1e-4 --iters $ITERS --seed $SEED --threads $THREADS --out $RUN_DIR"
}

if [[ ${1:-} == list ]]; then
  for (( i = 0; i < N_RUNS; i++ )); do
    run $i
    echo "# run $i (array task $(( i / PER_SETTING )): $SETTING)"
    echo "PYTHONHASHSEED=0 python train_rq2.py $ARGS"
  done
  exit 0
fi

cd "${SLURM_SUBMIT_DIR:-.}"
TASK=${SLURM_ARRAY_TASK_ID:?run with sbatch (array job), or use: bash $0 list}
(( TASK < ${#SETTINGS[@]} )) || { echo "array task $TASK out of range (0-$(( ${#SETTINGS[@]} - 1 )))"; exit 1; }

# The venv's Python is built on the cluster's Python module and needs its libraries (libffi etc.):
# load the same modules as aces_setup.sh, or `import torch` fails with "libffi.so.8: cannot open".
if [[ -n ${SLURM_JOB_ID:-} ]]; then
  type module &>/dev/null || source /etc/profile                 # make `module` available in batch shells
  set +u                                                         # Lmod scripts read unset variables
  module purge
  module load ${MODULES:-GCCcore/13.2.0 Python/3.11.5}
  set -u
fi

export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS OPENBLAS_NUM_THREADS=$THREADS
export PYTHONUNBUFFERED=1 PYTHONHASHSEED=0   # Catanatron's move order depends on string hashing

[[ -f $BASELINE ]] || { echo "missing $BASELINE"; exit 1; }
echo "==========================================================="
echo "Job: ${SLURM_ARRAY_JOB_ID:-?}_$TASK on $(hostname), started $(date -Is)"
echo "Setting: ${SETTINGS[$TASK]} | $PER_SETTING runs x $THREADS threads | Python: $PYTHON"
echo "==========================================================="

pids=() dirs=()
for (( i = TASK * PER_SETTING; i < (TASK + 1) * PER_SETTING; i++ )); do
  run $i
  last=$(printf "%s/iter_%04d.pt" "$RUN_DIR" $(( ITERS - 1 )))
  if [[ -f $last ]]; then
    echo "run $i $STRATEGY seed $SEED: already finished, skipping"
    continue
  fi
  rm -rf "$RUN_DIR"                     # an unfinished run restarts from scratch (log.jsonl is appended to)
  mkdir -p "$RUN_DIR"
  echo "run $i $STRATEGY seed $SEED: python train_rq2.py $ARGS"
  # shellcheck disable=SC2086
  "$PYTHON" -u train_rq2.py $ARGS > "$RUN_DIR/train.log" 2>&1 &
  pids+=($!) dirs+=("$RUN_DIR")
done

failed=0
for k in "${!pids[@]}"; do
  if wait "${pids[$k]}"; then
    echo "done:   ${dirs[$k]}"
  else
    echo "FAILED: ${dirs[$k]} (see ${dirs[$k]}/train.log)"
    failed=$(( failed + 1 ))
  fi
done
echo "Completed: $(date -Is), ${#pids[@]} runs started, $failed failed"
(( failed == 0 ))
