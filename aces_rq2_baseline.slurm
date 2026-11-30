#!/bin/bash
#SBATCH --job-name=rq2_baseline
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=06:00:00
#SBATCH --array=0-119
#SBATCH --output=slurm-%x-%A_%a.out
#SBATCH --error=slurm-%x-%A_%a.err
#
# RQ2 from the baseline (baseline/baseline.pt): every exchange strategy x every
# trading/reward setting x 3 seeds, one training run per array task, all at the same time.
# 8 strategies x 5 settings x 3 seeds = 120 tasks. One run is 200 iterations x 6,000 frames,
# about 1.5 h at ~25 s/iteration (trading runs somewhat longer), so the whole grid finishes
# within the 6 h limit once the tasks start.
#
# Submit from the repository root (on the cleanup branch, with baseline/baseline.pt present):
#     sbatch aces_rq2_baseline.slurm
# Print every command without running anything:
#     bash aces_rq2_baseline.slurm list
# Re-submit only some tasks (e.g. after a failure); finished runs are skipped anyway:
#     sbatch --array=5,17 aces_rq2_baseline.slurm
#
# Settings (trading:reward, rewards from rewardfn.py):
#   notrade:initial  notrade:simple                    trading off, as the baseline was trained
#   trade:initial    trade:simple    trade:simple_trade  player trading on
# simple_trade (trade-utility bonus) only runs with trading on: without trading no trade
# completes, so it would equal simple. The baseline has no trade actions; train_rq2.py widens
# it for trading runs (trained weights unchanged, new trade actions start at
# --new-action-bias, default -5: offers ~26% of the time when legal).
#
# Override with --export=ALL,NAME=value: PYTHON (interpreter), OUT (output root),
# ITERS (default 200), BASELINE (default baseline/baseline.pt), MODULES (modules to load,
# default "GCCcore/13.2.0 Python/3.11.5", as in aces_setup.sh).

set -euo pipefail

STRATEGIES=(none shared blend distill interleave interleave_wins interleave_c2 interleave_c10)
SETTINGS=(notrade:initial notrade:simple trade:initial trade:simple trade:simple_trade)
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

N_TASKS=$(( ${#STRATEGIES[@]} * ${#SETTINGS[@]} * ${#SEEDS[@]} ))
PYTHON=${PYTHON:-${SCRATCH:-$HOME}/venvs/catan/bin/python}
OUT=${OUT:-results/rq2_baseline}
ITERS=${ITERS:-200}
BASELINE=${BASELINE:-baseline/baseline.pt}
THREADS=${SLURM_CPUS_PER_TASK:-2}

# task id -> (strategy, reward, seed); seed varies fastest
task() {
  local id=$1 ns=${#SEEDS[@]} nr=${#SETTINGS[@]}
  SEED=${SEEDS[$(( id % ns ))]}
  SETTING=${SETTINGS[$(( id / ns % nr ))]}
  STRATEGY=${STRATEGIES[$(( id / (ns * nr) ))]}
  TRADING=${SETTING%%:*}; REWARD=${SETTING#*:}
  if [[ $TRADING == trade ]]; then TRADE_FLAG=--trading; else TRADE_FLAG=--no-trading; fi
  RUN_DIR=$OUT/${TRADING}_$REWARD/runs/${STRATEGY}_s$SEED
  CMD="PYTHONHASHSEED=0 python train_rq2.py $(strategy_args "$STRATEGY") $TRADE_FLAG --reward $REWARD --resume $BASELINE --lr 1e-4 --iters $ITERS --seed $SEED --threads $THREADS --out $RUN_DIR"
}

if [[ ${1:-} == list ]]; then
  for (( i = 0; i < N_TASKS; i++ )); do task $i; echo "# task $i"; echo "$CMD"; done
  exit 0
fi

cd "${SLURM_SUBMIT_DIR:-.}"
ID=${SLURM_ARRAY_TASK_ID:?run with sbatch (array job), or use: bash $0 list}
(( ID < N_TASKS )) || { echo "task $ID out of range (0-$((N_TASKS - 1)))"; exit 1; }
task "$ID"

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

echo "==========================================================="
echo "Job: ${SLURM_ARRAY_JOB_ID:-?}_$ID on $(hostname), started $(date -Is)"
echo "Strategy: $STRATEGY | Trading: $TRADING | Reward: $REWARD | Seed: $SEED | Threads: $THREADS"
echo "Python: $PYTHON"
echo "Command: $CMD"
echo "==========================================================="

[[ -f $BASELINE ]] || { echo "missing $BASELINE"; exit 1; }
last=$(printf "%s/iter_%04d.pt" "$RUN_DIR" $(( ITERS - 1 )))
if [[ -f $last ]]; then
  echo "already finished ($last exists), skipping"
  exit 0
fi

# shellcheck disable=SC2046
"$PYTHON" -u train_rq2.py $(strategy_args "$STRATEGY") $TRADE_FLAG --reward "$REWARD" --resume "$BASELINE" --lr 1e-4 \
  --iters "$ITERS" --seed "$SEED" --threads "$THREADS" --out "$RUN_DIR"
echo "Completed: $(date -Is)"
