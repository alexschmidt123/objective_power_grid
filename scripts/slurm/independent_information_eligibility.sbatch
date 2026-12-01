#!/bin/bash
#SBATCH --job-name=info-eligible
#SBATCH --account=jl3lab
#SBATCH --partition=batch
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:02:00
set -eu
python3 - "$1/cost_decision.json" "$SLURM_ARRAY_TASK_ID" <<'PY'
import json,sys
with open(sys.argv[1]) as stream:
    decision=json.load(stream)[sys.argv[2]]
print(decision)
sys.exit(0 if decision['production']=='eligible' else 3)
PY
