#!/bin/bash
#SBATCH -J v7-strategy
#SBATCH -A jl3lab
#SBATCH -p gpu_p
#SBATCH --gres=gpu:H100:1
#SBATCH -n 1
#SBATCH -c 4
#SBATCH --mem=64G
#SBATCH --time=04:00:00
set -euo pipefail
started=$(date +%s)
cd "${SLURM_SUBMIT_DIR:?}"
campaign=${1:?supply a new receipt directory}
method=${2:?select moe-sboed or moe-sboed-uniform}
horizon=${3:?select 15 or 30}
estimator=${4:?select spce or variational_ba}
module load PyTorch/2.1.2-foss-2023a-CUDA-12.1.1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
mkdir "$campaign"
git rev-parse HEAD > "$campaign/revision"
root="$HOME/objective_power_grid/experiments"
bank="$root/_legacy_archive/temp_research_20261115/scratch_runs/moe_hec_v2_icml_20261109/evaluation"
cfg=configs/moe_sboed/v7/v7_strategy.yaml
args=(--moe-sboed-v7 --method "$method" --horizon "$horizon" --estimator "$estimator"
      --config "$cfg" --experiments "$root" --bank-dir "$bank")
bash run.sh "${args[@]}" --profile --receipt "$campaign/profile-1"
charged=$(( $(date +%s) - started ))
python3 - "$campaign" "$cfg" "$charged" <<'PY'
import json, math, sys
from pathlib import Path
import yaml
folder = Path(sys.argv[1])
cfg = yaml.safe_load(Path(sys.argv[2]).read_text())
profile = Path((folder/'profile-1').read_text().strip())
estimate = json.loads((profile/'profile.json').read_text())['projected_seconds']
available = cfg['max_allocation_seconds'] - int(sys.argv[3]) - cfg['evaluation_reserve_seconds']
if not math.isfinite(estimate) or not 0 < estimate <= available:
    (folder/'budget-stop.json').write_text(json.dumps(dict(status='profile_exceeds_budget',
        projected_training_seconds=estimate, available_training_seconds=available)))
    sys.exit(3)
PY
exec bash run.sh "${args[@]}" --charged-seconds "$charged" --receipt "$campaign/full-1"
