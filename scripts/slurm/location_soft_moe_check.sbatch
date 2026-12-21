#!/bin/bash
#SBATCH -J soft-moe-test
#SBATCH -A jl3lab
#SBATCH -p batch
#SBATCH --ntasks=1
#SBATCH -c 1
#SBATCH --mem=6G
#SBATCH -t 00:10:00
#SBATCH -o reports/location_soft_moe_20261221/test-%j.log
set -euo pipefail
root=${SLURM_SUBMIT_DIR:?}
s="$root/reports/location_soft_moe_20261221"
cd "$root"
sha256sum --quiet -c "$s/checks.sha256"
export PATH="/work/jl3lab/yw25762/conda/power_grid/bin:$PATH" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONNOUSERSITE=1
cd "$(mktemp -d "${TMPDIR:-/tmp}/softmoe-test-$SLURM_JOB_ID-XXXXXXXX")"
python3 "$s/prepare.py" "$root" 101
export PYTHONPATH="$PWD"
bash -n run.sh
bash run.sh --config configs/moe_sboed/v6/soft_moe_8k.yaml --moe-sboed-v6 --soft-moe --method moe-sboed --help
/usr/bin/time -v python3 "$s/check.py"
