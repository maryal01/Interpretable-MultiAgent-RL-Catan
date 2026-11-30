#!/bin/bash
#SBATCH --job-name=rq2_eval
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --array=0-4
#SBATCH --output=slurm-%x-%A_%a.out
#SBATCH --error=slurm-%x-%A_%a.err
#
# Evaluate the aces_rq2_baseline.slurm grid and draw its figures, one array task per setting
# (0 notrade_initial, 1 notrade_simple, 2 trade_initial, 3 trade_simple, 4 trade_simple_trade).
# Run it once the training runs of that setting are finished (bash rq2_baseline_status.sh).
#
#     sbatch --account=<project> aces_rq2_eval.slurm               # all 5 settings
#     sbatch --account=<project> --array=3 aces_rq2_eval.slurm     # one setting
#
# For every run, every 20th checkpoint (plus before training and the last one): each of the
# 4 agents plays GAMES games against 3 OPPONENT bots, on the same game seeds for every
# checkpoint. The default opponent is the value bot: the baseline already beats random bots
# almost every game, so against random bots all learning curves would sit at ~100%.
# Evaluation is resumable: rows already in eval.csv are skipped.
#
# Writes into results/rq2_baseline/<setting>/:
#   eval.csv                       win rate and final VP per checkpoint and agent
#   summary_<opponent>.txt         per strategy: learning speed (auc), final win rate,
#                                  iterations to THRESHOLD, final diversity; learning-curve table
#   curves_<opponent>.csv          per-run learning curves
#   figures/*.png                  learning curves, diversity, speed vs diversity, ...
#
# Override with --export=ALL,NAME=value: OPPONENT (default value; or e.g. value,random,random),
# GAMES (default 40), EVERY (default 20), THRESHOLD (default 0.20), OUT, PYTHON, MODULES.

set -euo pipefail
SETTINGS=(notrade_initial notrade_simple trade_initial trade_simple trade_simple_trade)
OUT=${OUT:-results/rq2_baseline}
OPPONENT=${OPPONENT:-value}
GAMES=${GAMES:-40}
EVERY=${EVERY:-20}
THRESHOLD=${THRESHOLD:-0.20}
PYTHON=${PYTHON:-${SCRATCH:-$HOME}/venvs/catan/bin/python}
CPUS=${SLURM_CPUS_PER_TASK:-48}

cd "${SLURM_SUBMIT_DIR:-.}"
TASK=${SLURM_ARRAY_TASK_ID:?run with sbatch (array job)}
DIR=$OUT/${SETTINGS[$TASK]}
[[ -d $DIR/runs ]] || { echo "no runs in $DIR/runs"; exit 1; }

if [[ -n ${SLURM_JOB_ID:-} ]]; then      # the venv needs the Python module's libraries
  type module &>/dev/null || source /etc/profile
  set +u; module purge; module load ${MODULES:-GCCcore/13.2.0 Python/3.11.5}; set -u
fi
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1 PYTHONHASHSEED=0
tag=${OPPONENT//,/_}

echo "== $(date -Is) evaluate $DIR vs $OPPONENT ($GAMES games per agent, every $EVERY iterations)"
"$PYTHON" rq2_eval.py eval "$DIR"/runs/* --every "$EVERY" --games "$GAMES" --opponent "$OPPONENT" \
  --workers $(( CPUS - 1 )) --csv "$DIR/eval.csv"

echo "== $(date -Is) summary"
"$PYTHON" rq2_eval.py summary --csv "$DIR/eval.csv" --runs-dir "$DIR/runs" --opponent "$OPPONENT" \
  --threshold "$THRESHOLD" --out "$DIR/curves_$tag.csv" | tee "$DIR/summary_$tag.txt"

echo "== $(date -Is) figures"
"$PYTHON" plot_rq2.py --dir "$DIR" --opponent "$OPPONENT" --threshold "$THRESHOLD"
echo "== $(date -Is) done: $DIR/summary_$tag.txt, $DIR/figures/"
