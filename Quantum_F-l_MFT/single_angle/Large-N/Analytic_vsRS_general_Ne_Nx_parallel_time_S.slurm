#!/bin/bash
#SBATCH --account=def-nilic
#SBATCH --job-name=FLRS_NeNx
#SBATCH --time=168:00:00
#SBATCH --mem=64G
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --array=0-199
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err

# =====================================================
# Input parameters
# Submit as: sbatch Analytic_vsRS_general_Ne_Nx-large.slurm Ne Nx
# Example:   sbatch Analytic_vsRS_general_Ne_Nx-large.slurm 100 100
# =====================================================

Ne=$1
Nx=$2

if [[ -z "${Ne}" || -z "${Nx}" ]]; then
    echo "ERROR: Ne and Nx are required."
    echo "Usage: sbatch $0 Ne Nx"
    exit 1
fi

# =====================================================
# Job information
# =====================================================

scontrol update \
    JobId=${SLURM_JOB_ID} \
    JobName=FLRS_Ne${Ne}_Nx${Nx}

echo "=============================================="
echo "SLURM JOB INFORMATION"
echo "=============================================="
echo "Job ID          = ${SLURM_JOB_ID}"
echo "Array Job ID    = ${SLURM_ARRAY_JOB_ID}"
echo "Array Task ID   = ${SLURM_ARRAY_TASK_ID}"
echo "Ne              = ${Ne}"
echo "Nx              = ${Nx}"
echo "CPUs            = ${SLURM_CPUS_PER_TASK}"
echo "Memory          = 64G"
echo "Node            = $(hostname)"
echo "Started         = $(date)"
echo "=============================================="

# =====================================================
# Environment
# =====================================================

source /scratch/urahaman/Quantum-neutrino-Amol-Basu/env.sh

# Prevent BLAS/OpenMP libraries from spawning extra threads
# inside each ProcessPoolExecutor worker.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1

echo "=== MODULES ==="
module list 2>&1

echo "=== PYTHON ==="
which python
python --version

echo "=== SLURM ENVIRONMENT ==="
env | grep -Ei '^(SLURM)' | sort

# =====================================================
# Working directory
# =====================================================

cd /scratch/urahaman/Quantum-neutrino-Amol-Basu/Quantum_F-l_MFT/single_angle/Large-N \
    || exit 1

echo "Working directory:"
pwd

# Ensure log directory exists for the runtime memory log.
mkdir -p logs

# =====================================================
# Memory monitoring
# =====================================================

(
    while true; do
        echo "===== $(date) ====="

        sstat \
            -j ${SLURM_JOB_ID}.batch \
            --format=JobID,MaxRSS,AveRSS,MaxVMSize,AveVMSize

        sleep 30
    done
) > logs/memory_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}.log 2>&1 &

MONITOR_PID=$!

# =====================================================
# Run Python calculation
# =====================================================

echo "=============================================="
echo "STARTING PYTHON"
echo "=============================================="
echo "Python script   = Analytic_vsRS_general_Ne_Nx_parallel_time_S.py"
echo "S workers       = ${SLURM_CPUS_PER_TASK}"
echo "=============================================="

srun \
    --ntasks=1 \
    --cpus-per-task="${SLURM_CPUS_PER_TASK}" \
    python -u Analytic_vsRS_general_Ne_Nx_parallel_time_S.py \
    --Ne "${Ne}" \
    --Nx "${Nx}"

STATUS=$?

# =====================================================
# Stop memory monitor
# =====================================================

kill "${MONITOR_PID}" 2>/dev/null

# =====================================================
# Finish
# =====================================================

echo "=============================================="
echo "PYTHON FINISHED"
echo "=============================================="
echo "Array Task ID   = ${SLURM_ARRAY_TASK_ID}"
echo "Python status   = ${STATUS}"
echo "Finished        = $(date)"
echo "=============================================="

exit "${STATUS}"
