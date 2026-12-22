#!/bin/bash
#SBATCH -J normalized-scores
#SBATCH -A jl3lab
#SBATCH -p batch
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:15:00
#SBATCH -o reports/location_soft_moe_20261221/normalized_history/scores-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
study=reports/location_soft_moe_20261221/normalized_history
sha256sum --quiet -c "$study/launch.sha256"
export PATH="/work/jl3lab/yw25762/conda/power_grid/bin:$PATH" OPENBLAS_NUM_THREADS=1 PYTHONNOUSERSITE=1
python3 "$study/collect.py" --final
