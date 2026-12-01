#!/bin/bash
#SBATCH --job-name=sac-bypass-audit
#SBATCH --partition=batch
#SBATCH --account=jl3lab
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:10:00
set -eo pipefail
module load PyTorch/2.1.2-foss-2023a
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
receipts="$1"
output="$2"
for name in "${@:3}"; do
    cell=$(cat "$receipts/full-$name")
    python3 -m tools.moe_sboed.v6.history_sac_bypass_audit "$cell" "$output/$name.json"
done
