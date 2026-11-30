#!/bin/bash
#SBATCH --job-name=info2-cpu
#SBATCH --partition=batch
#SBATCH --account=jl3lab
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --constraint=Genoa
#SBATCH --mem=40G
#SBATCH --time=03:30:00
set -eo pipefail
module load PyTorch/2.1.2-foss-2023a
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
python3 -m unittest tools.tests.test_information_split
bash run.sh --config configs/moe_sboed/v6/information_split_seed101.yaml --information-split-study "$@"
