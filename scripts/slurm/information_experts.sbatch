#!/bin/bash
#SBATCH -J info-experts-v6
#SBATCH -A jl3lab
#SBATCH -p gpu_p
#SBATCH --gres=gpu:H100:1
#SBATCH -n 1
#SBATCH -c 4
#SBATCH --mem=64G
#SBATCH -t 04:00:00
set -euo pipefail
module load PyTorch/2.1.2-foss-2023a-CUDA-12.1.1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
phase=$1
receipts=$2
i=${SLURM_ARRAY_TASK_ID:?}
case "$i" in 0|1) h=15;; 2|3) h=30;; *) exit 2;; esac
root="$HOME/objective_power_grid/experiments"
args=(--horizon "$h" --receipt "$receipts/$phase-$i" --experiments "$root" --bank-dir "$root/_legacy_archive/temp_research_20261115/scratch_runs/moe_hec_v2_icml_20261109/evaluation")
if (( i%2 )); then args+=(--uniform); fi
case "$phase" in
profile) args+=(--profile);;
full) args+=(--charged-seconds "$(cat "$receipts/charged-$i")");;
*) exit 2;;
esac
exec python3 -m tools.moe_sboed.v6.information_experts "${args[@]}"
