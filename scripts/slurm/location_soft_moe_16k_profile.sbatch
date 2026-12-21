#!/bin/bash
#SBATCH -J sm-16k-speed
#SBATCH -A jl3lab
#SBATCH -p gpu_p
#SBATCH --gres=gpu:H100:1
#SBATCH --ntasks=1
#SBATCH -c 4
#SBATCH --mem=48G
#SBATCH -t 00:05:00
#SBATCH -o reports/location_soft_moe_20261221/k16/speed-%j.log
set -euo pipefail
root=${SLURM_SUBMIT_DIR:?}
s="$root/reports/location_soft_moe_20261221/k16"
cd "$root"
sha256sum --quiet -c "$s/checks.sha256"
export PATH="/work/jl3lab/yw25762/conda/power_grid/bin:$PATH" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONNOUSERSITE=1
cd "$(mktemp -d "${TMPDIR:-/tmp}/softmoe-test-$SLURM_JOB_ID-XXXXXXXX")"
python3 "$s/prepare.py" "$root" 101
export PYTHONPATH="$PWD"
bash -n run.sh
bash run.sh --config configs/moe_sboed/v6/soft_moe_16k.yaml --moe-sboed-v6 --soft-moe --method moe-sboed --help
/usr/bin/time -v python3 "$s/verify.py" cuda --time
