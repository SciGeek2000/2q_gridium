#!/bin/bash
# SLURM array: one (perturbation point, tune-up strategy) per task.
#   task = 4 * point + s,  s: 0 grad9  1 nm5  2 nm9  3 spsa9   (points 0-14 -> 0-59)
# Needs Figures/ThreeToneGate/asym/ models from asym_array.sbatch (same SCAN).
#   sbatch --account=pc_cos2phi --array=0-59 --export=ALL,SCAN=bias Simulations/ThreeToneGate/hpc/calib_array.sbatch
#SBATCH --job-name=ttg_calib
#SBATCH --partition=lr7
#SBATCH --qos=lr_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=8:00:00
#SBATCH --output=logs/ttg_calib_%A_%a.out

[ -n "${SLURM_JOB_ID:-}" ] || { echo "not inside a SLURM allocation; refusing to run"; exit 1; }
set -euo pipefail
RUNG=${RUNG:-k320}
BUDGET=${BUDGET:-400}
NOISE=${NOISE:-1e-4}
SCAN=${SCAN:-asym}
STRATS=(grad9 nm5 nm9 spsa9)
IDX=$((SLURM_ARRAY_TASK_ID / 4))
STRAT=${STRATS[$((SLURM_ARRAY_TASK_ID % 4))]}

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
PY="${GQ_ENV:-/global/scratch/users/$USER/envs/gkp_qchard}/bin/python"

mkdir -p logs Figures/ThreeToneGate/calib
echo "host $(hostname) job $SLURM_JOB_ID task $SLURM_ARRAY_TASK_ID scan $SCAN point $IDX strategy $STRAT"
"$PY" -u -m Simulations.ThreeToneGate.calibrate point --scan "$SCAN" --idx "$IDX" \
    --rung "$RUNG" --budget "$BUDGET" --noise "$NOISE" --strategies "$STRAT"
