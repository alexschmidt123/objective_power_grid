#!/bin/bash
#SBATCH -J history-gradient
#SBATCH -A jl3lab
#SBATCH -p batch
#SBATCH --ntasks=1
#SBATCH -c 6
#SBATCH --mem=24G
#SBATCH -t 00:20:00
#SBATCH --output=reports/location_soft_moe_20261221/history/routing-%j.log
set -euo pipefail
root="$SLURM_SUBMIT_DIR"
s="$root/reports/location_soft_moe_20261221/history"
cd "$root"
sha256sum --quiet -c "$s/inputs.sha256"
sha256sum --quiet -c "reports/location_soft_moe_20261221/paired/inputs.sha256"
sha256sum --quiet -c "$s/gradients.sha256"
export PATH="/work/jl3lab/yw25762/conda/power_grid/bin:$PATH" OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1 PYTHONNOUSERSITE=1
cd "$(mktemp -d "${TMPDIR:-/tmp}/moecheck-$SLURM_JOB_ID-XXXXXXXX")"
python3 "$s/prepare.py" "$root" 101 16
export PYTHONPATH="$PWD"
/usr/bin/time -v python3 "$s/route_gradients.py" "$SLURM_JOB_ID" "$1"
