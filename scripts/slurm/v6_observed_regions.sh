#!/bin/bash
#SBATCH --job-name=v6-regions
#SBATCH --account=jl3lab
#SBATCH --partition=batch
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=02:00:00
set -euo pipefail
data_root=${1:?Expected project data root}
case ${V6_AUDIT_ENV:-conda} in
    conda)
        export CONDA_PREFIX="/work/jl3lab/$USER/conda/power_grid" CONDA_DEFAULT_ENV=power_grid
        export PATH="$CONDA_PREFIX/bin:$PATH"
        ;;
    cpu-module)
        module load PyTorch/2.1.2-foss-2023a
        ;;
    *) echo "Unknown V6_AUDIT_ENV" >&2; exit 2 ;;
esac
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1
config=${2:-configs/moe_sboed/v6/observed_regions_seed101.yaml}
bash run.sh --config "$config" \
    --moe-sboed-v6 --observed-region-audit --data-root "$data_root" --experiments "$data_root/experiments"
