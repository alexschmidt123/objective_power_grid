#!/bin/bash
set -euo pipefail
r=$(cd "$(dirname "$0")" && pwd)
frozen="$r/../v6_original_shared_train10k_seed101_1214/labpc_eval_1215"
bank="$HOME/Documents/objective_power_grid/experiments/_legacy_archive/temp_research_20261115/scratch_runs/moe_hec_v2_icml_20261109/evaluation"
p="$HOME/miniconda3/envs/siqr_dad_py311/bin/python"
cd "$frozen/source"
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
exec 9>"$r/queue.lock"
flock -n 9
cd "$r"
sha256sum --quiet -c source.sha256
cd "$frozen/source"
start=$(date +%s)
"$p" "$r/verify.py" > "$r/verify.log" 2>&1
prep=$(( $(date +%s) - start ))
run_horizon() (
  set -e
  h=$1
  receipts="$r/T$h"
  mkdir "$receipts"
  start=$(( $(date +%s) - prep ))
  date --iso-8601=seconds > "$receipts/started"
  args=(--horizon "$h" --estimator spce --method moe-sboed --experiments "$receipts" --bank-dir "$bank")
  "$p" "$r/train.py" "${args[@]}" --profile --receipt "$receipts/profile-run"
  "$p" "$r/train.py" "${args[@]}" --receipt "$receipts/full-run" --charged-seconds "$(( $(date +%s) - start ))"
  "$p" "$r/paired_eval.py" "$(cat "$receipts/full-run")" "$bank" "$start"
  date --iso-8601=seconds > "$receipts/done"
)
for h in 15 30; do
  set +e
  run_horizon "$h" > "$r/T$h.log" 2>&1
  code=$?
  set -e
  if ((code)); then printf '%s\n' "$code" > "$r/T$h.failed"; fi
done
