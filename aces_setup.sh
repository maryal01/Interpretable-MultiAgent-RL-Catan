#!/usr/bin/env bash
# One-time setup on TAMU ACES (run on a login node, from the repo root):
#
#   cd $SCRATCH/Interpretable-MultiAgent-RL-Catan
#   bash aces_setup.sh
#
# Creates a virtual environment (default $SCRATCH/venvs/catan; home quotas are small)
# with the CPU build of PyTorch and this project's pinned dependencies, then runs the
# tests. Override the module list or venv path if they differ on your account:
#
#   MODULES="GCCcore/13.2.0 Python/3.11.5" VENV=$SCRATCH/venvs/catan bash aces_setup.sh
#
# If `module load` fails, list the available Pythons with:  module spider Python
# (any Python >= 3.11 works).
set -euo pipefail
cd "$(dirname "$0")"

MODULES=${MODULES:-"GCCcore/13.2.0 Python/3.11.5"}
VENV=${VENV:-$SCRATCH/venvs/catan}

module purge
module load $MODULES
python3 --version

if [[ ! -x $VENV/bin/python ]]; then
  python3 -m venv "$VENV"
fi
source "$VENV/bin/activate"
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU build; no CUDA download
pip install -e ".[dev]"
pip install scipy matplotlib tqdm                                     # summaries (CIs), figures, progress bars

python - <<'EOF'
import torch, torchrl, tensordict, catanatron
print("torch", torch.__version__, "| torchrl", torchrl.__version__, "| tensordict", tensordict.__version__)
EOF
PYTHONHASHSEED=0 python -m pytest -q test_catan_env.py
echo
echo "Environment ready: $VENV"
echo "Submit jobs with:  sbatch aces_rq2.slurm   (see the header of aces_rq2.slurm)"
