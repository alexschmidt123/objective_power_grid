#!/bin/bash
#SBATCH -J info-v6-report
#SBATCH -A jl3lab
#SBATCH -p batch
#SBATCH -n 1
#SBATCH -c 1
#SBATCH --mem=3G
#SBATCH -t 00:10:00
set -euo pipefail
module load matplotlib/3.7.2-gfbf-2023a
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
q="$HOME/query_fisher_repair_1202"
cd "$q"
python3 collect.py
python3 format_results.py
destination="$HOME/objective_power_grid/reports/query_fisher_repair_seed101_20261202"
mkdir -p "$destination"
for f in results/* METHOD.md source.sha256 evaluation.sha256 unit-tests.log fisher_check.json overlay.tgz; do
    target="$destination/${f##*/}"
    if test -e "$target"; then cmp "$f" "$target"; else cp --no-clobber "$f" "$target"; fi
done
