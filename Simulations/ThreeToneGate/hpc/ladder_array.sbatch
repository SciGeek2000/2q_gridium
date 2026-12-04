#!/bin/bash
# SLURM array: one cutoff-ladder rung per task (order = ladder.RUNGS).
#   0 fast  1 base  2 n1m4  3 n1m6  4 N4_12  5 k120  6 k240  7 k320  8 N101  9 N61  10 best
# Submit from the repo root in $SCRATCH on Lawrencium:
#   sbatch --account=pc_cos2phi --array=0-10 Simulations/ThreeToneGate/hpc/ladder_array.sbatch
#SBATCH --job-name=ttg_ladder
#SBATCH --partition=lr7
#SBATCH --qos=lr_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=28
#SBATCH --mem=160G
#SBATCH --time=24:00:00
#SBATCH --output=logs/ttg_ladder_%A_%a.out

[ -n "${SLURM_JOB_ID:-}" ] || { echo "not inside a SLURM allocation; refusing to run"; exit 1; }
set -euo pipefail
RUNGS=(fast base n1m4 n1m6 N4_12 k120 k240 k320 N101 N61 best)
RUNG=${RUNGS[$SLURM_ARRAY_TASK_ID]}
NLEV=${NLEV:-80}

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
PY="${GQ_ENV:-/global/scratch/users/$USER/envs/gkp_qchard}/bin/python"

mkdir -p logs Figures/ThreeToneGate/ladder
echo "host $(hostname) job $SLURM_JOB_ID task $SLURM_ARRAY_TASK_ID rung $RUNG nlev $NLEV"
/usr/bin/time -v "$PY" -m Simulations.ThreeToneGate.ladder run --rung "$RUNG" --nlev "$NLEV"
