#!/bin/bash
#SBATCH --job-name=dense-sac-control
#SBATCH --partition=gpu_p
#SBATCH --account=jl3lab
#SBATCH --gres=gpu:H100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=04:00:00
set -eo pipefail
module load PyTorch/2.1.2-foss-2023a-CUDA-12.1.1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
root="$HOME/objective_power_grid/experiments"
bank="$root/_legacy_archive/temp_research_20261115/scratch_runs/moe_hec_v2_icml_20261109/evaluation"
args=(--config configs/moe_sboed/v6/dense_history_sac.yaml --history-sac --moe-sboed-v6 --method dense-sac --schedule v6-envelope --bank-dir "$bank" --experiments "$root")
python3 -m unittest tools.tests.test_dense_history_sac
bash run.sh "${args[@]}" --smoke --receipt "$1/dense-smoke"
bash run.sh "${args[@]}" --receipt "$1/dense-full"
