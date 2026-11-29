#!/usr/bin/env bash
set -euo pipefail
study=${V6_STUDY_DIR:?}
project=${V6_PROJECT_DIR:?}
saved=${V6_SAVED_BASELINES:?}
cfg=configs/moe_sboed/v6/scientific_roles_seed101.yaml
bank="$project/experiments/_legacy_archive/temp_research_20261115/scratch_runs/moe_hec_v2_icml_20261109/evaluation"
cd "$study/source"
if [[ ${1:?} == submit ]]; then
    mkdir "$study/jobs"
    git rev-parse HEAD > "$study/jobs/revision"
    gpu=(-A jl3lab -p gpu_p --ntasks=1 -c 4 --mem=48G --gres=gpu:H100:1)
    submit() {
        local stage=$1
        shift
        job=$(sbatch --parsable --kill-on-invalid-dep=yes "$@" -J "v6roles-$stage" -o "$study/$stage-%A_%a.log" "scripts/slurm/v6_scientific_roles.sh" "$stage")
        echo "$stage $job" | tee -a "$study/jobs/ids"
    }
    submit smoke "${gpu[@]}" -t 00:15:00
    submit train "${gpu[@]}" --array=0-1 -t 04:10:00 --dependency="afterok:$job"
    submit evaluate "${gpu[@]}" --array=0-1 -t 01:00:00 --dependency="aftercorr:$job"
    submit report -A jl3lab -p batch --ntasks=1 -c 1 --mem=4G -t 00:10:00 --dependency="afterany:$job"
    exit
fi
test "$(git rev-parse HEAD)" = "$(cat "$study/jobs/revision")"
export CONDA_PREFIX="/work/jl3lab/$USER/conda/power_grid" CONDA_DEFAULT_ENV=power_grid
export PATH="$CONDA_PREFIX/bin:$PATH" PYTHONPATH=. PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=2
methods=(moe-sboed moe-sboed-uniform)
flags=(--moe-sboed-v6 --config "$cfg")
case $1 in
smoke)
    python -m tools.moe_sboed.v6.scientific_role_report "$study" "$saved" "$bank" --preflight
    python -c 'import torch; assert torch.cuda.is_available()'
    for method in "${methods[@]}"; do
        bash run.sh "${flags[@]}" --seed 101 --method "$method" --experiments "$project/experiments" --smoke
    done
    ;;
train)
    i=${SLURM_ARRAY_TASK_ID:?}
    nvidia-smi --query-gpu=timestamp,name,utilization.gpu,memory.used --format=csv -l 30 > "$study/$i.gpu.csv" &
    sampler=$!
    trap 'kill "$sampler" 2>/dev/null || true' EXIT
    bash run.sh "${flags[@]}" --seed 101 --method "${methods[i]}" --experiments "$project/experiments" | tee "$study/$i.train"
    awk '/^OUTPUT / {print $2;exit}' "$study/$i.train" > "$study/$i.path"
    ;;
evaluate)
    i=${SLURM_ARRAY_TASK_ID:?}
    bash run.sh "${flags[@]}" --method "${methods[i]}" --evaluate --run-dir "$(cat "$study/$i.path")" --allow-time-limited --bank-dir "$bank"
    ;;
report)
    sacct -X -j "$(awk '{print $2}' "$study/jobs/ids" | paste -sd,)" -P --format=JobID,State,Elapsed,ExitCode,AllocTRES > "$study/accounting.tsv"
    python -m tools.moe_sboed.v6.scientific_role_report "$study" "$saved" "$bank"
    ;;
*) exit 2 ;;
esac
