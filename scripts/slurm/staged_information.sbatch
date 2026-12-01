#!/bin/bash
#SBATCH -J staged-v6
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
h=$((15+15*(i/4)))
est=spce; if (( (i/2)%2 )); then est=variational_ba; fi
method=moe-sboed; if (( i%2 )); then method=moe-sboed-uniform; fi
root="$HOME/objective_power_grid/experiments"
args=(--staged-information --moe-sboed-v6 --method "$method" --config configs/moe_sboed/v6/staged_information.yaml --horizon "$h" --estimator "$est" --experiments "$root" --bank-dir "$root/_legacy_archive/temp_research_20261115/scratch_runs/moe_hec_v2_icml_20261109/evaluation" --receipt "$receipts/$phase-$i")
if [[ "$phase" == profile ]]; then
  python3 -m unittest tools.tests.test_staged_information
  args+=(--profile)
elif [[ "$phase" == full ]]; then
  args+=(--charged-seconds "$(cat "$receipts/charged-$i")")
else
  exit 2
fi
bash run.sh "${args[@]}"
