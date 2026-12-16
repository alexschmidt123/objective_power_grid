#!/bin/bash
#SBATCH -J v6-joint-ba
#SBATCH -A jl3lab
#SBATCH -p gpu_p
#SBATCH --gres=gpu:H100:1
#SBATCH -n 1
#SBATCH -c 4
#SBATCH --mem=64G
#SBATCH -t 04:00:00
#SBATCH --array=15,30
set -euo pipefail
started=$(date +%s)
cd "${SLURM_SUBMIT_DIR:?}"
record=${1:?campaign directory required}
h=${SLURM_ARRAY_TASK_ID:?}
[[ "$h" == 15 || "$h" == 30 ]]
module load PyTorch/2.1.2-foss-2023a-CUDA-12.1.1 tqdm/4.66.1-GCCcore-12.3.0 scikit-learn/1.3.1-gfbf-2023a
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
sha256sum --quiet -c "$record/source.sha256"
V6_TEST_DEVICE=cuda python3 -m unittest tools.tests.test_native_joint_actor > "$record/smoke-T$h.log" 2>&1
root="$HOME/objective_power_grid/experiments"
bank="$root/_legacy_archive/temp_research_20261115/scratch_runs/moe_hec_v2_icml_20261109/evaluation"
validation=enforce
if [[ ${2:-} == --skip-posterior-validation ]]; then
    validation=skip
elif [[ $# != 1 ]]; then
    exit 2
fi
read -r preparation < "$record/preparation-seconds"
exec python3 -m tools.moe_sboed.v6.native_collaborative \
    --config configs/moe_sboed/v6/native_joint_actor.yaml --horizon "$h" \
    --posterior-validation-mode "$validation" --bank-dir "$bank" --experiments "$root" --receipt "$record/full-T$h" \
    --charged-seconds "$(( $(date +%s) - started + preparation ))"
