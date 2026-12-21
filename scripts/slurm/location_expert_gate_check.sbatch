#!/bin/bash
#SBATCH -J gate-test
#SBATCH -A jl3lab
#SBATCH -p batch
#SBATCH --ntasks=1
#SBATCH -c 1
#SBATCH --mem=10G
#SBATCH -t 00:10:00
#SBATCH -o reports/location_soft_moe_20261221/expert_gate/test-%j.log
set -euo pipefail
root=${SLURM_SUBMIT_DIR:?}
s="$root/reports/location_soft_moe_20261221/expert_gate"
cd "$root"
sha256sum --quiet -c "reports/location_soft_moe_20261221/paired/inputs.sha256"
sha256sum --quiet -c "reports/location_soft_moe_20261221/history/inputs.sha256"
sha256sum --quiet -c "$s/inputs.sha256"
export PATH="/work/jl3lab/yw25762/conda/power_grid/bin:$PATH" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONNOUSERSITE=1
cd "$(mktemp -d "${TMPDIR:-/tmp}/gate-test-$SLURM_JOB_ID-XXXXXXXX")"
python3 "$s/prepare.py" "$root"
export PYTHONPATH="$PWD"
bash -n run.sh
for mode in stage adaptive; do
    bash run.sh --config configs/moe_sboed/v6/expert_gate_${mode}_16k.yaml --moe-sboed-v6 --expert-gate --method moe-sboed --help
done
/usr/bin/time -v python3 "$s/verify.py" cpu
