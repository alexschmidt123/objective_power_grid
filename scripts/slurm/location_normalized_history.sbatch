#!/bin/bash
#SBATCH -A jl3lab
#SBATCH -p gpu_p
#SBATCH --gres=gpu:H100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=19:59:00
#SBATCH --no-requeue
#SBATCH -J normalized-history
#SBATCH -o reports/location_soft_moe_20261221/normalized_history/slurm-%j.log
set -euo pipefail
root=${SLURM_SUBMIT_DIR:?}
cd "$root"
study="$root/reports/location_soft_moe_20261221/normalized_history"
h=${1:?}
seed=${2:?}
[[ "$h" =~ ^(15|30)$ && "$seed" =~ ^10[1-5]$ ]]
for spec in "$study/launch.sha256" "$study/inputs.sha256" "reports/location_soft_moe_20261221/history/inputs.sha256" "reports/location_soft_moe_20261221/paired/inputs.sha256"; do
    sha256sum --quiet -c "$spec"
done
export PATH="/work/jl3lab/yw25762/conda/power_grid/bin:$PATH"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONNOUSERSITE=1
group="$study/T${h}_seed${seed}"
mkdir "$group"
echo "$SLURM_JOB_ID" > "$group/job"
lscpu > "$group/cpu.txt"
work=$(mktemp -d "${TMPDIR:-/tmp}/normalized-$SLURM_JOB_ID-XXXXXXXX")
cd "$work"
unset PYTHONPATH
python3 "$study/prepare.py" "$root" "$seed"
export PYTHONPATH="$work"
bank="$root/experiments/_legacy_archive/temp_research_20261115/scratch_runs/moe_hec_v2_icml_20261109/evaluation"
sha256sum run.sh normalized_controls.py src/research/moe_sboed/v6/normalized_history.py tools/moe_sboed/v6/normalized_history.py tools/moe_sboed/v6/{information_experts,soft_moe_update}.py src/research/moe_sboed/v6/{soft_moe,history_soft_moe,location_episode_contrasts}.py > "$group/runtime.sha256"
modes=(full dispatch combine)
if [[ "$h" == 15 && "$seed" != 101 ]]; then
    modes=(full uniform dispatch combine)
fi
failed=0
for mode in "${modes[@]}"; do
    cell="${group}_$mode"
    mkdir "$cell"
    echo "$SLURM_JOB_ID" > "$cell/job"
    echo "Starting T=$h seed=$seed mode=$mode at $(date -Is)"
    if bash "$study/fit.sh" "$root" "$study" "$bank" "$cell" "$h" "$seed" "$mode" > "$cell/fit.log" 2>&1; then
        echo "Verified $cell at $(date -Is)"
    else
        failed=1
        tail -25 "$cell/fit.log"
        echo "Failed $cell at $(date -Is)" >&2
    fi
done
exit "$failed"
