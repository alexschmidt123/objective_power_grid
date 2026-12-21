#!/bin/bash
#SBATCH -J moe-cpu-check
#SBATCH -A jl3lab
#SBATCH -p batch
#SBATCH --ntasks=1
#SBATCH -c 12
#SBATCH --mem=24G
#SBATCH -t 00:15:00
#SBATCH --output=reports/location_soft_moe_20261221/paired/probe-%j.log
set -euo pipefail
root="$SLURM_SUBMIT_DIR"
s="$root/reports/location_soft_moe_20261221/paired"
cd "$root"
sha256sum --quiet -c "$s/inputs.sha256"
export PATH="/work/jl3lab/yw25762/conda/power_grid/bin:$PATH" OMP_NUM_THREADS=12 OPENBLAS_NUM_THREADS=1 PYTHONNOUSERSITE=1
cd "$(mktemp -d "${TMPDIR:-/tmp}/moecheck-$SLURM_JOB_ID-XXXXXXXX")"
python3 "$s/prepare.py" "$root" 101 16
export PYTHONPATH="$PWD"
g++ -O3 -march=native -fno-math-errno -fopenmp -fPIC -shared "$s/terminal_check.cpp" -o score.so
/usr/bin/time -v python3 "$s/cpu_probe.py" "$SLURM_JOB_ID"
