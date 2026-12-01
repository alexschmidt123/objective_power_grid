#!/bin/bash
#SBATCH --job-name=info-cost
#SBATCH --account=jl3lab
#SBATCH --partition=batch
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:05:00
set -eo pipefail
python3 -m tools.moe_sboed.v6.information_allocation "$@"
