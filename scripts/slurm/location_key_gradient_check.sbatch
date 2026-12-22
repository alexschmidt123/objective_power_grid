#!/bin/bash
#SBATCH -J key-grad
#SBATCH -A jl3lab
#SBATCH -p batch
#SBATCH --ntasks=1
#SBATCH -c 1
#SBATCH --mem=10G
#SBATCH -t 00:15:00
#SBATCH -o reports/location_soft_moe_20261221/key_gradient/test-%j.log
set -euo pipefail
sha256sum --quiet -c "reports/location_soft_moe_20261221/expert_gate/inputs.sha256"
root=${SLURM_SUBMIT_DIR:?}
s="$root/reports/location_soft_moe_20261221/key_gradient"
cd "$root"
sha256sum --quiet -c "reports/location_soft_moe_20261221/paired/inputs.sha256"
sha256sum --quiet -c "reports/location_soft_moe_20261221/history/inputs.sha256"
sha256sum --quiet -c "$s/inputs.sha256"
export PATH="/work/jl3lab/yw25762/conda/power_grid/bin:$PATH" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONNOUSERSITE=1
for seed in 101 102 103 104 105; do
unset PYTHONPATH
cd "$(mktemp -d "${TMPDIR:-/tmp}/gate-test-$SLURM_JOB_ID-XXXXXXXX")"
python3 "$s/prepare.py" "$root" "$seed"
export PYTHONPATH="$PWD"
bash -n run.sh
python3 -m py_compile "$s/collect.py"
for mode in detached adaptive uniform; do
    bash run.sh --config configs/moe_sboed/v6/key_${mode}_16k.yaml --moe-sboed-v6 --key-gradient --method moe-sboed --help
done
/usr/bin/time -v python3 "$s/verify.py" cpu "$seed"
done
