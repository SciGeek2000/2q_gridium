#!/bin/bash
# One-time: build the conda env in $SCRATCH on a compute node (not on the login node).
#   sbatch --account=pc_cos2phi Simulations/StateTracking/hpc/make_env.sbatch
# Resumable: if a previous build was cut off, the pip step installs only what is missing.
#SBATCH --job-name=gq_env
#SBATCH --partition=lr7
#SBATCH --qos=lr_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=logs/gq_env_%j.out

[ -n "${SLURM_JOB_ID:-}" ] || { echo "not inside a SLURM allocation; refusing to run"; exit 1; }
set -euo pipefail
module load miniforge3/25.9.1
ENV=${GQ_ENV:-/global/scratch/users/$USER/envs/gkp_qchard}
export CONDA_PKGS_DIRS=/global/scratch/users/$USER/conda_pkgs
export PIP_CACHE_DIR=/global/scratch/users/$USER/pip_cache
mkdir -p "$(dirname "$ENV")"
if [ ! -x "$ENV/bin/python" ]; then
    conda env create -q -p "$ENV" -f environment-portable.yml
fi
eval "$(conda shell.bash hook)"
conda activate "$ENV"
REQ=/global/scratch/users/$USER/gq_req_$SLURM_JOB_ID.txt
sed -n 's/^ *- \([A-Za-z0-9_.-]*==[^ ]*\)$/\1/p' environment-portable.yml > "$REQ"
pip install --progress-bar off -r "$REQ"
rm -f "$REQ"
python -c "import numpy, scipy, scqubits, qutip; print('numpy', numpy.__version__, 'scipy', scipy.__version__); numpy.show_config()"
python -c "import Simulations.StateTracking.grid_quality as g; print('grid_quality import ok')"
