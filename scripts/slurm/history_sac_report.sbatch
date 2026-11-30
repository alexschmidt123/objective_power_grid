#!/bin/bash
#SBATCH --job-name=v6-sac-report
#SBATCH --partition=batch
#SBATCH --account=jl3lab
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=5G
#SBATCH --time=00:10:00
set -eo pipefail
module load matplotlib/3.7.2-gfbf-2023a
export OMP_NUM_THREADS=2 MPLBACKEND=Agg
python3 -m tools.moe_sboed.v6.history_sac_report "$@"
