#!/bin/bash
# Each invocation runs a fresh profile and fit in separate Python processes.
set -euo pipefail
root=$1
study=$2
bank=$3
cell=$4
h=$5
seed=$6
mode=$7
started=$(date +%s)
method=moe-sboed
if [[ "$mode" == uniform ]]; then method=moe-sboed-uniform; fi
cfg="configs/moe_sboed/v6/normalized_history_${mode}_16k.yaml"
sha256sum "$cfg" > "$cell/config.sha256"
nvidia-smi --query-gpu=timestamp,name,utilization.gpu,memory.used --format=csv -l 15 > "$cell/gpu.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
/usr/bin/time -v -o "$cell/verification-resources.txt" python3 "$study/verify_fit.py" cuda "$mode" "$seed" "$h" > "$cell/verification.log"
args=(--config "$cfg" --moe-sboed-v6 --normalized-history --method "$method" --horizon "$h" --estimator spce --experiments "$root/experiments" --bank-dir "$bank")
/usr/bin/time -v -o "$cell/profile-resources.txt" bash run.sh "${args[@]}" --profile --receipt "$cell/profile-run"
cat "$(cat "$cell/profile-run")/profile.json"
/usr/bin/time -v -o "$cell/process-resources.txt" bash run.sh "${args[@]}" --charged-seconds "$(( $(date +%s) - started ))" --receipt "$cell/full-run"
run=$(cat "$cell/full-run")
cat "$run/status.json"
test -s "$run/evaluation.json"
/usr/bin/time -v -o "$cell/control-resources.txt" python3 normalized_controls.py --config "$cfg" --run "$run" --bank "$bank"
python3 "$study/collect.py" "$h" "$seed" "$mode"
