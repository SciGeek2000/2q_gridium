#!/bin/bash
# SLURM array: tune-up (naive, nm5, grad9) on linearly interpolated small-bias
# devices, one bias_fine.TUNE_POINTS entry per task (0-9).
# Needs Figures/ThreeToneGate/asym/bias_k320_p00, p01, p05, p09 (.npz).
#   sbatch --account=pc_cos2phi --array=0-9 Simulations/ThreeToneGate/hpc/bias_fine_array.sbatch
#SBATCH --job-name=ttg_biasfine
#SBATCH --partition=lr7
#SBATCH --qos=lr_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=8:00:00
#SBATCH --output=logs/ttg_biasfine_%A_%a.out

[ -n "${SLURM_JOB_ID:-}" ] || { echo "not inside a SLURM allocation; refusing to run"; exit 1; }
set -euo pipefail
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
PY="${GQ_ENV:-/global/scratch/users/$USER/envs/gkp_qchard}/bin/python"

mkdir -p logs
echo "host $(hostname) job $SLURM_JOB_ID task $SLURM_ARRAY_TASK_ID"
"$PY" -u -m Simulations.ThreeToneGate.bias_fine tune --idx "$SLURM_ARRAY_TASK_ID"
