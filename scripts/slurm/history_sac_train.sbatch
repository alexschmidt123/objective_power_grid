#!/bin/bash
#SBATCH --job-name=v6-history-sac
#SBATCH --partition=gpu_p
#SBATCH --account=jl3lab
#SBATCH --gres=gpu:H100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
set -eo pipefail
module load PyTorch/2.1.2-foss-2023a-CUDA-12.1.1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
h="$1"
method="$2"
bash run.sh --config "configs/moe_sboed/v6/history_sac_T${h}.yaml" --history-sac --moe-sboed-v6 \
    --method "$method" --schedule "$3" --bank-dir "$4" --experiments "$5" --receipt "$6/full-$h-$method"
