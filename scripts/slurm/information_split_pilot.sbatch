#!/bin/bash
#SBATCH --job-name=info2-pilot
#SBATCH --partition=gpu_p
#SBATCH --account=jl3lab
#SBATCH --gres=gpu:H100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
set -eo pipefail
module load PyTorch/2.1.2-foss-2023a-CUDA-12.1.1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
python3 -m unittest tools.tests.test_information_split
bash run.sh --config configs/moe_sboed/v6/information_split_seed101.yaml --information-split-study "$@"
