#!/bin/bash
#SBATCH -J staged-cost
#SBATCH -A jl3lab
#SBATCH -p batch
#SBATCH -n 1
#SBATCH -c 1
#SBATCH --mem=2G
#SBATCH -t 00:05:00
set -eu
python3 -m tools.moe_sboed.v6.staged_budget "$@"
