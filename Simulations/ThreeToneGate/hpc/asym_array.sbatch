#!/bin/bash
# SLURM array: one perturbation point per task (order = asym_scan.SCANS[$SCAN]).
#   SCAN=asym: KITE asymmetry, 15 points (0-14)
#   SCAN=bias: bias offsets ng / phi_ext / theta_ext up to 1 %, 15 points (0-14)
# Submit from the repo root in $SCRATCH on Lawrencium:
#   sbatch --account=pc_cos2phi --array=0-14 --export=ALL,SCAN=bias Simulations/ThreeToneGate/hpc/asym_array.sbatch
#SBATCH --job-name=ttg_asym
#SBATCH --partition=lr7
#SBATCH --qos=lr_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/ttg_asym_%A_%a.out

[ -n "${SLURM_JOB_ID:-}" ] || { echo "not inside a SLURM allocation; refusing to run"; exit 1; }
set -euo pipefail
RUNG=${RUNG:-k320}
NLEV=${NLEV:-80}
SCAN=${SCAN:-asym}

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
PY="${GQ_ENV:-/global/scratch/users/$USER/envs/gkp_qchard}/bin/python"

mkdir -p logs Figures/ThreeToneGate/asym
echo "host $(hostname) job $SLURM_JOB_ID task $SLURM_ARRAY_TASK_ID scan $SCAN rung $RUNG nlev $NLEV"
/usr/bin/time -v "$PY" -u -m Simulations.ThreeToneGate.asym_scan point --scan "$SCAN" \
    --idx "$SLURM_ARRAY_TASK_ID" --rung "$RUNG" --nlev "$NLEV"
