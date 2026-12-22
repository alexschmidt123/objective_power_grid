#!/bin/bash
#SBATCH -J normalized-check
#SBATCH -A jl3lab
#SBATCH -p batch
#SBATCH --ntasks=1
#SBATCH -c 1
#SBATCH --mem=10G
#SBATCH -t 00:15:00
#SBATCH -o reports/location_soft_moe_20261221/normalized_history/test-%j.log
set -euo pipefail
root=${SLURM_SUBMIT_DIR:-$PWD}
cd "$root"
s="$root/reports/location_soft_moe_20261221/normalized_history"
sha256sum --quiet -c "$s/inputs.sha256"
sha256sum --quiet -c "reports/location_soft_moe_20261221/history/inputs.sha256"
sha256sum --quiet -c "reports/location_soft_moe_20261221/paired/inputs.sha256"
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
    export PATH="/work/jl3lab/yw25762/conda/power_grid/bin:$PATH"
fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONNOUSERSITE=1
if (( $# == 0 )); then set -- 101; fi
for seed in "$@"; do
    unset PYTHONPATH
    cd "$(mktemp -d "${TMPDIR:-/tmp}/normalized-$seed-XXXXXXXX")"
    python3 "$s/prepare.py" "$root" "$seed"
    export PYTHONPATH="$PWD"
    bash -n run.sh
    python3 -m py_compile normalized_controls.py
    bash run.sh --config configs/moe_sboed/v6/normalized_history_full_16k.yaml --moe-sboed-v6 --normalized-history --method moe-sboed --help >/dev/null
    /usr/bin/time -v python3 "$root/scripts/checks/normalized_history.py" "$seed"
done
