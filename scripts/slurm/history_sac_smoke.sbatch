#!/bin/bash
#SBATCH --job-name=v6-sac-smoke
#SBATCH --partition=batch
#SBATCH --account=jl3lab
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:10:00
set -eo pipefail
module load PyTorch/2.1.2-foss-2023a
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
python3 -m unittest tools.tests.test_history_sac
for h in 15 30; do
    for method in moe-sboed moe-sboed-uniform; do
        bash run.sh --config "configs/moe_sboed/v6/history_sac_T${h}.yaml" --history-sac --moe-sboed-v6 \
            --method "$method" --bank-dir "$1" --experiments "$2" --receipt "$3/smoke-$h-$method" --smoke
    done
done
