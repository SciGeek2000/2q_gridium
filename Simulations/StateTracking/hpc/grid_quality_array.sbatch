#!/bin/bash
# SLURM array: four-mode grid-quality points along a hardness path.
# One task = one (point, variant).  Task id t -> point = t / 2, variant = (s23, device)[t % 2].
# Environment knobs: GQ_PATH (A|B, default A), QUALITY (default|fast|check), N1MAX (auto|int),
# GQ_EXTRA (extra CLI args, e.g. --no-parity-sectors).
# Submit from the repo root in $SCRATCH on Lawrencium; the account must be given on the command line:
#   sbatch --account=<pc_xxx> --array=0-11 --export=ALL,GQ_PATH=A Simulations/StateTracking/hpc/grid_quality_array.sbatch
#   sbatch --account=<pc_xxx> --array=0-11 --export=ALL,GQ_PATH=B Simulations/StateTracking/hpc/grid_quality_array.sbatch
# Measured (v1, n1max=4): p0-p3 4-17 GB, p4-p5 24-35 GB.  v2 (n1max auto = 5..7) is ~1.7x larger.
# lr7 is shared (billed per core), up to 512 GB/node.  Keep arrays far below the 100-job limit.
#SBATCH --job-name=gq_hard
#SBATCH --partition=lr7
#SBATCH --qos=lr_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=28
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=logs/gq_%A_%a.out

[ -n "${SLURM_JOB_ID:-}" ] || { echo "not inside a SLURM allocation; refusing to run"; exit 1; }

set -euo pipefail
QUALITY=${QUALITY:-default}
GQ_PATH=${GQ_PATH:-A}
N1MAX=${N1MAX:-auto}
GQ_EXTRA=${GQ_EXTRA:-}
VARIANTS=(s23 device)
POINT=$(( SLURM_ARRAY_TASK_ID / 2 ))
VARIANT=${VARIANTS[$(( SLURM_ARRAY_TASK_ID % 2 ))]}

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK

PY="${GQ_ENV:-/global/scratch/users/$USER/envs/gkp_qchard}/bin/python"

mkdir -p logs Figures/StateTracking/grid_quality
echo "host $(hostname) job $SLURM_JOB_ID task $SLURM_ARRAY_TASK_ID path $GQ_PATH point $POINT variant $VARIANT quality $QUALITY n1max $N1MAX extra '$GQ_EXTRA'"
# shellcheck disable=SC2086
/usr/bin/time -v "$PY" -m Simulations.StateTracking.grid_quality fourmode \
    --path "$GQ_PATH" --point "$POINT" --variant "$VARIANT" --quality "$QUALITY" \
    --n1max "$N1MAX" $GQ_EXTRA
