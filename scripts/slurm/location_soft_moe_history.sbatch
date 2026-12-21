#!/bin/bash
#SBATCH -A jl3lab
#SBATCH -p gpu_p
#SBATCH --gres=gpu:H100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=1-16:00:00
#SBATCH --no-requeue
#SBATCH -J soft-moe
#SBATCH -o reports/location_soft_moe_20261221/history/slurm-%j.log
set -euo pipefail
started=$(date +%s)
root=${SLURM_SUBMIT_DIR:?}
pair="$root/reports/location_soft_moe_20261221/history"
k=${3:?}
[[ "$k" =~ ^(8|16)$ ]]
study="$pair/k$k"
h=${1:?}
mode=${2:?}
seed=101
[[ "$h" =~ ^(15|30)$ ]]
case "$mode" in
    full) method=moe-sboed; cfg=configs/moe_sboed/v6/soft_moe_history_${k}k.yaml ;;
    uniform) method=moe-sboed-uniform; cfg=configs/moe_sboed/v6/soft_moe_uniform_history_${k}k.yaml ;;
    *) exit 2 ;;
esac
cell="$study/T${h}_seed${seed}_$mode"
mkdir -p "$study"
mkdir "$cell"
echo "$SLURM_JOB_ID" > "$cell/job"
sha256sum --quiet -c "reports/location_soft_moe_20261221/paired/inputs.sha256"
sha256sum --quiet -c "$pair/inputs.sha256"
export PATH="/work/jl3lab/yw25762/conda/power_grid/bin:$PATH" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONNOUSERSITE=1
work=$(mktemp -d "${TMPDIR:-/tmp}/soft-moe-$SLURM_JOB_ID-XXXXXXXX")
cd "$work"
python3 "$pair/prepare.py" "$root" "$seed" "$k"
export PYTHONPATH="$work"
sha256sum run.sh "$cfg" tools/moe_sboed/v6/{information_experts,soft_moe,soft_moe_update}.py src/research/moe_sboed/v6/{soft_moe,history_soft_moe,location_episode_contrasts}.py > "$cell/runtime.sha256"
lscpu > "$cell/cpu.txt"
nvidia-smi --query-gpu=timestamp,name,utilization.gpu,memory.used --format=csv -l 15 > "$cell/gpu.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
bank="$root/experiments/_legacy_archive/temp_research_20261115/scratch_runs/moe_hec_v2_icml_20261109/evaluation"
/usr/bin/time -v -o "$cell/verification-resources.txt" python3 "$pair/verify.py" cuda "$k" > "$cell/verification.log"
cat "$cell/verification.log"
args=(--config "$cfg" --moe-sboed-v6 --soft-moe --method "$method" --horizon "$h" --estimator spce --experiments "$root/experiments" --bank-dir "$bank")
/usr/bin/time -v -o "$cell/profile-resources.txt" bash run.sh "${args[@]}" --profile --receipt "$cell/profile-run"
cat "$(cat "$cell/profile-run")/profile.json"
/usr/bin/time -v -o "$cell/process-resources.txt" bash run.sh "${args[@]}" --charged-seconds "$(( $(date +%s) - started ))" --receipt "$cell/full-run"
run=$(cat "$cell/full-run")
cat "$run/status.json"
python3 "$pair/collect.py"
test -s "$run/evaluation.json"
/usr/bin/time -v -o "$cell/control-resources.txt" python3 history_controls.py --config "$cfg" --run "$run" --bank "$bank"
python3 "$pair/collect.py"
