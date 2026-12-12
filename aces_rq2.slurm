#!/bin/bash
#SBATCH --job-name=rq2-catan
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=96
#SBATCH --mem=128G
#SBATCH --time=08:00:00
#SBATCH --output=%x-%j.out
##SBATCH --account=XXXXXXXXXXXX      # uncomment and set if your HPRC account requires it
##SBATCH --mail-type=END,FAIL
##SBATCH --mail-user=you@tamu.edu
#
# RQ2 experiments on one ACES CPU node. One job = one experiment; every training run of
# that experiment runs at the same time (default 18 runs on 96 cores), then evaluation,
# profiles, figures and the comparison table, exactly as on the laptop.
#
# One-time setup:  bash aces_setup.sh      (see that file)
# Submit from the repo root:
#
#   sbatch aces_rq2.slurm                                  # EXPERIMENT=imitation_rl (default)
#   sbatch --export=ALL,EXPERIMENT=imitate aces_rq2.slurm  # imitation learning only
#   sbatch --export=ALL,EXPERIMENT=pilot aces_rq2.slurm    # curriculum from scratch
#   sbatch --export=ALL,EXPERIMENT=full --time=24:00:00 aces_rq2.slurm
#
# EXPERIMENT
#   imitate       imitate.py: clone the value bot + DAgger -> $IMITATION_DIR/iter_000{0,1,2}.pt
#   imitation_rl  RL from the imitation policy ($INIT; made first with imitate.py if missing):
#                 run_rq2_curriculum_pilot.sh with --init, critic warm-up and the KL anchor.
#                 none / shared / interleave x simple / trade reward x 3 seeds, 200 iterations.
#   pilot         the same pilot from scratch (no --init)
#   full          run_rq2_curriculum.sh: the full grid (500 iterations, curriculum up to value:3);
#                 FROM_IMITATION=1 starts it from the imitation policy as well
#
# Other settings (pass with --export=ALL,NAME=value,...):
#   ROOT           output folder (default per experiment: results/rq2_imitation_rl,
#                  results/rq2_curriculum_pilot, results/rq2_curriculum)
#   ONLY           exchange conditions (default "none shared interleave")
#   SEEDS          default "0 1 2"
#   INIT           imitation checkpoint (default $IMITATION_DIR/iter_0001.pt)
#   IMITATION_DIR  default results/imitation/value_trading
#   BASELINE_CSV   self-play baseline evaluations to reuse (default
#                  results/rq2_curriculum_pilot/selfplay/eval.csv, if present). The self-play
#                  checkpoints themselves (10 GB) are not needed on ACES.
#   VENV, MODULES  as in aces_setup.sh
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

EXPERIMENT=${EXPERIMENT:-imitation_rl}
MODULES=${MODULES:-"GCCcore/13.2.0 Python/3.11.5"}
VENV=${VENV:-$SCRATCH/venvs/catan}
IMITATION_DIR=${IMITATION_DIR:-results/imitation/value_trading}
INIT=${INIT:-$IMITATION_DIR/iter_0001.pt}
BASELINE_CSV=${BASELINE_CSV:-results/rq2_curriculum_pilot/selfplay/eval.csv}
CPUS=${SLURM_CPUS_PER_TASK:-96}

module purge
module load $MODULES
source "$VENV/bin/activate"
export PY="$VENV/bin/python"
export PYTHONHASHSEED=0                    # Catanatron's move order depends on string hashing
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1   # no BLAS oversubscription
chmod +x run_rq2_curriculum.sh run_rq2_curriculum_pilot.sh

# Size the parallel runs to the node: all runs at once, the remaining cores as torch threads.
export ONLY=${ONLY:-"none shared interleave"}
export SEEDS=${SEEDS:-"0 1 2"}
n_runs=$(( $(wc -w <<< "$ONLY") * $(wc -w <<< "$SEEDS") * 2 ))   # x 2 rewards
export JOBS=${JOBS:-$n_runs}
threads=$(( (CPUS - 8) / JOBS )); (( threads < 1 )) && threads=1; (( threads > 4 )) && threads=4
export THREADS=${THREADS:-$threads}

echo "== $(date '+%F %T') job $SLURM_JOB_ID on $(hostname): EXPERIMENT=$EXPERIMENT, $CPUS cpus"
echo "   ONLY=$ONLY SEEDS=$SEEDS -> $JOBS runs in parallel x $THREADS threads"
"$PY" -c "import torch; print('   torch', torch.__version__)"

run_imitate() {
  if [[ -f $IMITATION_DIR/iter_0002.pt ]]; then
    echo "== imitation policy already in $IMITATION_DIR (delete it to redo)"
  else
    echo "== $(date '+%F %T') imitation learning -> $IMITATION_DIR"
    "$PY" imitate.py --trading --workers $((CPUS - 2)) --threads 8 --out "$IMITATION_DIR"
  fi
}

baseline_args() {   # reuse self-play baseline evaluations if we have them
  local root=$1
  if [[ -f $BASELINE_CSV && ! -f $root/selfplay/eval.csv ]]; then
    echo "BASELINE_FROM=$BASELINE_CSV"
  fi
}

case "$EXPERIMENT" in
  imitate)
    run_imitate
    ;;
  imitation_rl)
    [[ -f $INIT ]] || run_imitate
    ROOT=${ROOT:-results/rq2_imitation_rl}
    echo "== $(date '+%F %T') RL from $INIT -> $ROOT"
    env ROOT="$ROOT" $(baseline_args "$ROOT") \
        EXTRA="--init $INIT --critic-warmup 10 --bc-anchor 1.0 --bc-anchor-iters 100" \
        ./run_rq2_curriculum_pilot.sh
    ;;
  pilot)
    ROOT=${ROOT:-results/rq2_curriculum_pilot}
    echo "== $(date '+%F %T') curriculum pilot from scratch -> $ROOT"
    env ROOT="$ROOT" $(baseline_args "$ROOT") ./run_rq2_curriculum_pilot.sh
    ;;
  full)
    ROOT=${ROOT:-results/rq2_curriculum}
    extra=""
    if [[ ${FROM_IMITATION:-0} == 1 ]]; then
      [[ -f $INIT ]] || run_imitate
      extra="--init $INIT --critic-warmup 10 --bc-anchor 1.0 --bc-anchor-iters 100"
    fi
    echo "== $(date '+%F %T') full grid -> $ROOT ${extra:+(from $INIT)}"
    env ROOT="$ROOT" EXTRA="$extra" EVAL_WORKERS=16 ./run_rq2_curriculum.sh
    ;;
  *)
    echo "unknown EXPERIMENT=$EXPERIMENT (imitate | imitation_rl | pilot | full)"; exit 1
    ;;
esac
echo "== $(date '+%F %T') job done"
