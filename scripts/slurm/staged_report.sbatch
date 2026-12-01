#!/bin/bash
#SBATCH -J staged-report
#SBATCH -A jl3lab
#SBATCH -p batch
#SBATCH -n 1
#SBATCH -c 1
#SBATCH --mem=4G
#SBATCH -t 00:05:00
set -eu
module load PyTorch/2.1.2-foss-2023a-CUDA-12.1.1
python3 -m tools.moe_sboed.v6.staged_report "$1"
