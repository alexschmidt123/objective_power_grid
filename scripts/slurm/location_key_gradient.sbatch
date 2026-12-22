#!/bin/bash
#SBATCH -A jl3lab
#SBATCH -p gpu_p
#SBATCH --gres=gpu:H100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=19:59:00
#SBATCH --no-requeue
#SBATCH -J key-grad-fit
#SBATCH -o reports/location_soft_moe_20261221/key_gradient/slurm-%j.log
set -euo pipefail
sha256sum --quiet -c "reports/location_soft_moe_20261221/expert_gate/inputs.sha256"
started=$(date +%s)
root=${SLURM_SUBMIT_DIR:?}
pair="$root/reports/location_soft_moe_20261221/key_gradient"
h=30
seed=${2:?}
[[ "$seed" =~ ^10[1-5]$ ]]
mode=${1:?}
[[ "$mode" =~ ^(adaptive|detached|uniform)$ ]]
[[ "$seed" != 101 || "$mode" == detached ]]
method=moe-sboed
control=gate_controls.py
if [[ "$mode" == uniform ]]; then
    method=moe-sboed-uniform
    control=history_controls.py
fi
cfg=configs/moe_sboed/v6/key_${mode}_16k.yaml
cell="$pair/T${h}_seed${seed}_$mode"
sha256sum --quiet -c "reports/location_soft_moe_20261221/history/inputs.sha256"
mkdir "$cell"
echo "$SLURM_JOB_ID" > "$cell/job"
sha256sum --quiet -c "reports/location_soft_moe_20261221/paired/inputs.sha256"
sha256sum --quiet -c "$pair/inputs.sha256"
export PATH="/work/jl3lab/yw25762/conda/power_grid/bin:$PATH" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONNOUSERSITE=1
work=$(mktemp -d "${TMPDIR:-/tmp}/soft-moe-$SLURM_JOB_ID-XXXXXXXX")
cd "$work"
python3 "$pair/prepare.py" "$root" "$seed"
export PYTHONPATH="$work"
sha256sum src/research/moe_sboed/v6/key_gradient.py tools/moe_sboed/v6/key_gradient.py "$control" run.sh "$cfg" gate_controls.py tools/moe_sboed/v6/{information_experts,expert_gate,soft_moe_update}.py src/research/moe_sboed/v6/{soft_moe,history_soft_moe,expert_gate,location_episode_contrasts}.py > "$cell/runtime.sha256"
lscpu > "$cell/cpu.txt"
nvidia-smi --query-gpu=timestamp,name,utilization.gpu,memory.used --format=csv -l 15 > "$cell/gpu.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
bank="$root/experiments/_legacy_archive/temp_research_20261115/scratch_runs/moe_hec_v2_icml_20261109/evaluation"
/usr/bin/time -v -o "$cell/verification-resources.txt" python3 "$pair/verify.py" cuda "$seed" > "$cell/verification.log"
cat "$cell/verification.log"
args=(--config "$cfg" --moe-sboed-v6 --key-gradient --method "$method" --horizon "$h" --estimator spce --experiments "$root/experiments" --bank-dir "$bank")
/usr/bin/time -v -o "$cell/profile-resources.txt" bash run.sh "${args[@]}" --profile --receipt "$cell/profile-run"
cat "$(cat "$cell/profile-run")/profile.json"
/usr/bin/time -v -o "$cell/process-resources.txt" bash run.sh "${args[@]}" --charged-seconds "$(( $(date +%s) - started ))" --receipt "$cell/full-run"
run=$(cat "$cell/full-run")
cat "$run/status.json"
python3 "$pair/collect.py" "$mode" "$seed"
test -s "$run/evaluation.json"
/usr/bin/time -v -o "$cell/control-resources.txt" python3 "$control" --config "$cfg" --run "$run" --bank "$bank"
python3 "$pair/collect.py" "$mode" "$seed"
