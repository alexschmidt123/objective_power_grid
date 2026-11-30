#!/bin/bash
#SBATCH --job-name=v6-L2-pilot
#SBATCH --account=jl3lab
#SBATCH --partition=batch
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:30:00
set -euo pipefail
module load PyTorch/2.1.2-foss-2023a
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
bash run.sh --config configs/moe_sboed/v6/level2_feasibility.yaml --level2-feasibility --experiments "${1:?Expected experiment output root}"
