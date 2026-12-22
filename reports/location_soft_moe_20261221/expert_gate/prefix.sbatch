#!/bin/bash
#SBATCH -J gate-prefix
#SBATCH -A jl3lab
#SBATCH -p batch
#SBATCH --ntasks=1
#SBATCH -c 12
#SBATCH --mem=24G
#SBATCH -t 00:20:00
#SBATCH --output=reports/location_soft_moe_20261221/expert_gate/prefix-%j.log
set -euo pipefail
root="$SLURM_SUBMIT_DIR"
s="$root/reports/location_soft_moe_20261221/expert_gate"
cd "$root"
sha256sum --quiet -c "$s/inputs.sha256"
sha256sum --quiet -c "reports/location_soft_moe_20261221/paired/inputs.sha256"
sha256sum --quiet -c "$s/prefix.sha256"
sha256sum --quiet -c "reports/location_soft_moe_20261221/history/inputs.sha256"
export PATH="/work/jl3lab/yw25762/conda/power_grid/bin:$PATH" OMP_NUM_THREADS=12 OPENBLAS_NUM_THREADS=1 PYTHONNOUSERSITE=1
cd "$(mktemp -d "${TMPDIR:-/tmp}/moecheck-$SLURM_JOB_ID-XXXXXXXX")"
python3 "$s/prepare.py" "$root"
export PYTHONPATH="$PWD"
g++ -O3 -march=native -fno-math-errno -fopenmp -fPIC -shared "$root/reports/location_soft_moe_20261221/paired/terminal_check.cpp" -o score.so
/usr/bin/time -v python3 "$s/prefix.py" "$SLURM_JOB_ID"
