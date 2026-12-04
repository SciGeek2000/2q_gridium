#!/bin/bash
# SLURM array: one pulse optimisation per task.
# TABLE is a text file; line (SLURM_ARRAY_TASK_ID+1) holds the arguments passed to
#   python -m Simulations.ThreeToneGate.optimize <line>
# e.g.  sin2 --rungs base,k240,N101 --offsets 0,0.3 --T 306.19 --tag sin2_robust_T306
#       rich --rungs base,k240,N101 --offsets 0,0.3 --T 306.19 --nfourier 3 --seed 2 --init Figures/ThreeToneGate/pulses/sin2_robust_T306.json
# Lines starting with '#' and blank lines are skipped *before* indexing.
# Submit from the repo root in $SCRATCH on Lawrencium:
#   TABLE=Simulations/ThreeToneGate/hpc/tables/stage2.txt \
#   sbatch --account=pc_cos2phi --array=0-<n-1> --export=ALL Simulations/ThreeToneGate/hpc/opt_array.sbatch
# The propagation uses small dense matrices (24-48 levels), so a few threads are enough.
#SBATCH --job-name=ttg_opt
#SBATCH --partition=lr7
#SBATCH --qos=lr_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=12:00:00
#SBATCH --output=logs/ttg_opt_%A_%a.out

[ -n "${SLURM_JOB_ID:-}" ] || { echo "not inside a SLURM allocation; refusing to run"; exit 1; }
set -euo pipefail
: "${TABLE:?set TABLE=<path to argument table>}"
ARGS=$(grep -vE '^\s*(#|$)' "$TABLE" | sed -n "$((SLURM_ARRAY_TASK_ID + 1))p")
[ -n "$ARGS" ] || { echo "no line $SLURM_ARRAY_TASK_ID in $TABLE"; exit 1; }

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
PY="${GQ_ENV:-/global/scratch/users/$USER/envs/gkp_qchard}/bin/python"

mkdir -p logs Figures/ThreeToneGate/pulses
echo "host $(hostname) job $SLURM_JOB_ID task $SLURM_ARRAY_TASK_ID"
echo "args: $ARGS"
# shellcheck disable=SC2086
/usr/bin/time -v "$PY" -u -m Simulations.ThreeToneGate.optimize $ARGS
