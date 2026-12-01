#!/bin/bash
#SBATCH -J v6-route-replay
#SBATCH -A jl3lab
#SBATCH -p batch
#SBATCH -n 1
#SBATCH -c 4
#SBATCH --mem=6G
#SBATCH -t 00:12:00
#SBATCH --array=0-24%12
set -eu
module load PyTorch/2.1.2-foss-2023a-CUDA-12.1.1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
bank="$HOME/objective_power_grid/experiments/_legacy_archive/temp_research_20261115/scratch_runs/moe_hec_v2_icml_20261109/evaluation"
archive=$(cat "$HOME/independent_information_1201_receipts/full-4")
bash run.sh --config configs/moe_sboed/v6/staged_information.yaml --staged-diagnostic --moe-sboed-v6 --method moe-sboed --shard "$SLURM_ARRAY_TASK_ID" --archive "$archive" --bank-dir "$bank" --out "$1"
