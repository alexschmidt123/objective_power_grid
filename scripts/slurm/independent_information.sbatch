#!/bin/bash
#SBATCH --job-name=independent-info
#SBATCH --account=jl3lab
#SBATCH --partition=gpu_p
#SBATCH --gres=gpu:H100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=04:00:00
set -euo pipefail
module load PyTorch/2.1.2-foss-2023a-CUDA-12.1.1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
phase=$1
receipts=$2
id=${SLURM_ARRAY_TASK_ID:?}
horizons=(15 15 15 15 30 30 30 30)
estimators=(spce spce variational_ba variational_ba spce spce variational_ba variational_ba)
methods=(moe-sboed moe-sboed-uniform moe-sboed moe-sboed-uniform moe-sboed moe-sboed-uniform moe-sboed moe-sboed-uniform)
root="$HOME/objective_power_grid/experiments"
bank="$root/_legacy_archive/temp_research_20261115/scratch_runs/moe_hec_v2_icml_20261109/evaluation"
args=(--config "configs/moe_sboed/v6/independent_information_${estimators[id]}_T${horizons[id]}.yaml" --independent-information --moe-sboed-v6 --method "${methods[id]}" --experiments "$root" --bank-dir "$bank" --receipt "$receipts/$phase-$id")
case "$phase" in
  profile) python3 -m unittest tools.tests.test_information_router
           args+=(--profile) ;;
  full) profile_dir=$(cat "$receipts/profile-$id")
        charged=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["allocation_scope_seconds"]+30)' "$profile_dir/results.json")
        args+=(--charged-seconds "$charged") ;;
  *) exit 2 ;;
esac
bash run.sh "${args[@]}"
