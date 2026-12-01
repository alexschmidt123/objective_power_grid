#!/bin/bash
#SBATCH --job-name=info-report
#SBATCH --account=jl3lab
#SBATCH --partition=batch
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00
set -eo pipefail
module load matplotlib/3.7.2-gfbf-2023a
export OMP_NUM_THREADS=2 MPLBACKEND=Agg
python3 -m tools.moe_sboed.v6.information_report "$1"
