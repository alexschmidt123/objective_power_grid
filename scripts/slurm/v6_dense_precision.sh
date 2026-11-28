#!/usr/bin/env bash
set -euo pipefail
study=${V6_STUDY_DIR:?}
project=${V6_PROJECT_DIR:?}
previous=${V6_REFERENCE_DIR:?}
cd "$(git rev-parse --show-toplevel)"
cfg=${V6_PAIR_CONFIG:-configs/moe_sboed/v6/observed_precision_dense_seed101.yaml}
case "$cfg" in
    configs/moe_sboed/v6/observed_precision_dense_seed101.yaml) label=v6d ;;
    configs/moe_sboed/v6/observed_shared_ac_seed101.yaml) label=v6ac ;;
    *) echo "Unsupported paired study config $cfg" >&2; exit 2 ;;
esac
case ${1:?} in
submit)
    mkdir "$study/jobs"
    git rev-parse HEAD > "$study/jobs/revision"
    gpu=(--ntasks=1 -c 4 --mem=48G -A jl3lab -p gpu_p --gres=gpu:H100:1)
    submit() {
        local name=$1
        shift
        job=$(sbatch --parsable --kill-on-invalid-dep=yes "$@" -J "$label-$name" -o "$study/$name-%A_%a.log" scripts/slurm/v6_dense_precision.sh "$name")
        echo "$name $job" | tee -a "$study/jobs/ids"
    }
    submit smoke "${gpu[@]}" -t 00:15:00
    submit train "${gpu[@]}" --array=0-1 -t 04:30:00 --dependency="afterok:$job"
    submit report -A jl3lab -p batch --ntasks=1 -c 1 --mem=4G -t 00:10:00 --dependency="afterany:$job"
    ;;
smoke|train|report)
    test "$(git rev-parse HEAD)" = "$(cat "$study/jobs/revision")"
    export CONDA_PREFIX="/work/jl3lab/$USER/conda/power_grid" CONDA_DEFAULT_ENV=power_grid
    export PATH="$CONDA_PREFIX/bin:$PATH" PYTHONPATH=. PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=2
    if [[ $1 == report ]]; then
        sacct -X -j "$(awk '{print $2}' "$study/jobs/ids" | paste -sd,)" -P --format=JobID,State,Elapsed,ExitCode,AllocTRES > "$study/accounting.tsv"
        python -m tools.moe_sboed.v6.dense_precision_result "$study" "$previous" "$cfg"
        exit
    fi
    methods=(moe-sboed moe-sboed-uniform)
    flags=(--moe-sboed-v6 --config "$cfg")
    if [[ $1 == smoke ]]; then
        python -c 'import torch; assert torch.cuda.is_available()'
        for method in "${methods[@]}"; do
            bash run.sh "${flags[@]}" --seed 101 --method "$method" --experiments "$project/experiments" --smoke
        done
        exit
    fi
    i=${SLURM_ARRAY_TASK_ID:?}
    flags+=(--method "${methods[i]}")
    nvidia-smi --query-gpu=timestamp,name,utilization.gpu,memory.used --format=csv -l 30 > "$study/$i.gpu.csv" &
    sampler=$!
    trap 'kill "$sampler" 2>/dev/null || true' EXIT
    bash run.sh "${flags[@]}" --seed 101 --experiments "$project/experiments" | tee "$study/$i.train"
    run=$(awk '/^OUTPUT / {print $2;exit}' "$study/$i.train")
    printf '%s\n' "$run" > "$study/$i.path"
    flags+=(--evaluate --run-dir "$run" --allow-time-limited)
    bash run.sh "${flags[@]}" --development --bank-dir "$project/experiments/location_finding/moe_sboed_v5_history_20261119"
    bash run.sh "${flags[@]}" --bank-dir "$project/experiments/_legacy_archive/temp_research_20261115/scratch_runs/moe_hec_v2_icml_20261109/evaluation"
    ;;
*) exit 2;;
esac
