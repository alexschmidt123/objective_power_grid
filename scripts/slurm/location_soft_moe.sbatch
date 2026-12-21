#!/bin/bash
#SBATCH -A jl3lab
#SBATCH -p gpu_p
#SBATCH --gres=gpu:H100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --no-requeue
#SBATCH -J soft-moe
#SBATCH -o reports/location_soft_moe_20261221/slurm-%j.log
set -euo pipefail
started=$(date +%s)
root=${SLURM_SUBMIT_DIR:?}
study="$root/reports/location_soft_moe_20261221"
h=${1:?}
mode=${2:?}
seed=101
[[ "$h" =~ ^(15|30)$ ]]
case "$mode" in
    full) method=moe-sboed; cfg=configs/moe_sboed/v6/soft_moe_8k.yaml ;;
    uniform) method=moe-sboed-uniform; cfg=configs/moe_sboed/v6/soft_moe_uniform_8k.yaml ;;
    *) exit 2 ;;
esac
cell="$study/T${h}_seed${seed}_$mode"
mkdir "$cell"
echo "$SLURM_JOB_ID" > "$cell/job"
sha256sum --quiet -c "$study/inputs.sha256"
module load PyTorch/2.1.2-foss-2023a-CUDA-12.1.1 tqdm/4.66.1-GCCcore-12.3.0 scikit-learn/1.3.1-gfbf-2023a
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
work=$(mktemp -d "${TMPDIR:-/tmp}/soft-moe-$SLURM_JOB_ID-XXXXXXXX")
cd "$work"
python3 "$study/prepare.py" "$root" "$seed"
export PYTHONPATH="$work${PYTHONPATH:+:$PYTHONPATH}"
sha256sum run.sh "$cfg" tools/moe_sboed/v6/{information_experts,soft_moe,soft_moe_update}.py src/research/moe_sboed/v6/soft_moe.py > "$cell/runtime.sha256"
lscpu > "$cell/cpu.txt"
nvidia-smi --query-gpu=timestamp,name,utilization.gpu,memory.used --format=csv -l 15 > "$cell/gpu.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
bank="$root/experiments/_legacy_archive/temp_research_20261115/scratch_runs/moe_hec_v2_icml_20261109/evaluation"
args=(--config "$cfg" --moe-sboed-v6 --soft-moe --method "$method" --horizon "$h" --estimator spce --experiments "$root/experiments" --bank-dir "$bank")
/usr/bin/time -v -o "$cell/profile-resources.txt" bash run.sh "${args[@]}" --profile --receipt "$cell/profile-run"
/usr/bin/time -v -o "$cell/process-resources.txt" bash run.sh "${args[@]}" --charged-seconds "$(( $(date +%s) - started ))" --receipt "$cell/full-run"
run=$(cat "$cell/full-run")
cat "$run/status.json"
python3 "$study/collect.py"
test -s "$run/evaluation.json"
/usr/bin/time -v -o "$cell/control-resources.txt" python3 "$study/controls.py" --config "$cfg" --run "$run" --bank "$bank"
python3 "$study/collect.py"
