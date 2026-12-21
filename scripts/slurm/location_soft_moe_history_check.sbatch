#!/bin/bash
#SBATCH -J sm-pair-test
#SBATCH -A jl3lab
#SBATCH -p batch
#SBATCH --ntasks=1
#SBATCH -c 1
#SBATCH --mem=10G
#SBATCH -t 00:10:00
#SBATCH -o reports/location_soft_moe_20261221/history/test-%j.log
set -euo pipefail
root=${SLURM_SUBMIT_DIR:?}
s="$root/reports/location_soft_moe_20261221/history"
cd "$root"
sha256sum --quiet -c "reports/location_soft_moe_20261221/paired/inputs.sha256"
sha256sum --quiet -c "$s/inputs.sha256"
export PATH="/work/jl3lab/yw25762/conda/power_grid/bin:$PATH" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONNOUSERSITE=1
for k in 8 16; do
    cd "$(mktemp -d "${TMPDIR:-/tmp}/pair-test-$SLURM_JOB_ID-XXXXXXXX")"
    python3 "$s/prepare.py" "$root" 101 "$k"
    export PYTHONPATH="$PWD"
    bash -n run.sh
    bash run.sh --config configs/moe_sboed/v6/soft_moe_history_${k}k.yaml --moe-sboed-v6 --soft-moe --method moe-sboed --help
    python3 "$s/check.py"
    python3 "$s/verify.py" cpu "$k"
done
echo "PASS history checks"
