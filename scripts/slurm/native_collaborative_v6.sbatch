#!/bin/bash
#SBATCH -J v6-native-collab
#SBATCH -A jl3lab
#SBATCH -p gpu_p
#SBATCH --gres=gpu:H100:1
#SBATCH -n 1
#SBATCH -c 4
#SBATCH --mem=64G
#SBATCH -t 04:00:00
#SBATCH --array=0-3
set -euo pipefail
started=$(date +%s)
cd "${SLURM_SUBMIT_DIR:?}"
campaign=${1:?supply a fresh campaign directory}
cell=${SLURM_ARRAY_TASK_ID:?}
case "$cell" in
    0|1) horizon=15 ;;
    2|3) horizon=30 ;;
    *) exit 2 ;;
esac
prior_seconds=0
if [[ -f "$campaign/prior-seconds-$cell" ]]; then
    read -r prior_seconds < "$campaign/prior-seconds-$cell"
    [[ "$prior_seconds" =~ ^[0-9]+$ ]]
fi
args=()
case "${2:-}" in
    "") ;;
    --shared-feature-coordination) ;;
    --shared-expert-critic) args+=(--shared-expert-critic) ;;
    --task-initialized-routing) args+=(--task-initialized-routing --posterior-validation-mode report-only) ;;
    --undiscounted-design|--uniform-expert-start)
        [[ $cell == 2 || $cell == 3 ]] || exit 2
        args+=(--task-initialized-routing --undiscounted-design --posterior-validation-mode report-only)
        if [[ ${2:-} == --uniform-expert-start ]]; then args+=(--uniform-expert-start); fi
        if [[ $cell == 2 ]]; then args+=(--stage-peer-credit --critic-route-control); fi ;;
    --critic-route-control)
        [[ $cell == 2 ]] || exit 2
        args+=(--task-initialized-routing --stage-peer-credit --critic-route-control --posterior-validation-mode report-only) ;;
    --stage-peer-credit)
        [[ $cell == 2 ]] || exit 2
        args+=(--task-initialized-routing --stage-peer-credit --posterior-validation-mode report-only) ;;
    --interleaved-ba)
        [[ $# == 2 ]] || exit 2
        args+=(--config configs/moe_sboed/v6/native_ba_interleaved_7_2.yaml --posterior-validation-mode report-only)
        sha256sum --quiet -c "$campaign/source.sha256"
        read -r prior_seconds < "$campaign/preparation-seconds"
        ;;
    --report-only) args+=(--posterior-validation-mode report-only) ;;
    *) echo "Unknown campaign option: $2" >&2; exit 2 ;;
esac
# Optional, separately recorded corrections for matched learned/uniform campaigns.
for correction in "${@:3}"; do
    case "$correction" in
        --normalized-expert-fusion|--normalized-ba-density) args+=("$correction") ;;
        *) echo "Unknown correction: $correction" >&2; exit 2 ;;
    esac
done
runner=(python3 -m tools.moe_sboed.v6.native_collaborative)
if [[ ${2:-} == --shared-feature-coordination ]]; then
    [[ $# == 2 ]] || { echo "Shared-feature runs use the versioned configuration" >&2; exit 2; }
    method=moe-sboed
    if ((cell % 2)); then method=moe-sboed-uniform; fi
    runner=(bash run.sh --config configs/moe_sboed/v6/native_shared_features.yaml
            --moe-sboed-v6 --native-collaborative --method "$method")
elif ((cell % 2)); then
    args+=(--uniform)
fi
module load PyTorch/2.1.2-foss-2023a-CUDA-12.1.1 tqdm/4.66.1-GCCcore-12.3.0 scikit-learn/1.3.1-gfbf-2023a
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
root="$HOME/objective_power_grid/experiments"
bank="$root/_legacy_archive/temp_research_20261115/scratch_runs/moe_hec_v2_icml_20261109/evaluation"
test "$(git rev-parse HEAD)" = "$(cat "$campaign/revision")"
tests=(tools.tests.test_native_collaborative_v6)
if [[ ${2:-} == --interleaved-ba ]]; then tests+=(tools.tests.test_native_interleaved_ba); fi
if [[ ${2:-} == --task-initialized-routing || ${2:-} == --stage-peer-credit || ${2:-} == --critic-route-control || ${2:-} == --undiscounted-design || ${2:-} == --uniform-expert-start ]]; then
    sha256sum --quiet -c "$campaign/source.sha256"
    tests+=(tools.tests.test_task_initialized_v6.TaskInitializedTests.test_native_pair)
fi
if [[ ${2:-} == --stage-peer-credit ]]; then tests+=(tools.tests.test_ba_stage_peer); fi
if [[ ${2:-} == --critic-route-control ]]; then tests+=(tools.tests.test_ba_stage_peer tools.tests.test_ba_critic_control); fi
if [[ ${2:-} == --undiscounted-design ]]; then tests+=(tools.tests.test_undiscounted_design); fi
if [[ ${2:-} == --uniform-expert-start ]]; then tests+=(tools.tests.test_uniform_expert_start tools.tests.test_undiscounted_design); fi
if (( $# > 2 )); then
    sha256sum --quiet -c "$campaign/source.sha256"
    tests+=(tools.tests.test_native_ba_mechanism tools.tests.test_native_ba_gradient)
fi
if [[ ${2:-} == --shared-feature-coordination ]]; then
    sha256sum --quiet -c "$campaign/source.sha256"
    tests+=(tools.tests.test_shared_feature_coordination tools.tests.test_native_ba_gradient)
fi
V6_TEST_DEVICE=cuda python3 -m unittest "${tests[@]}" > "$campaign/smoke-$cell.log" 2>&1
exec "${runner[@]}" --horizon "$horizon" "${args[@]}" \
    --bank-dir "$bank" --experiments "$root" --receipt "$campaign/full-$cell" \
    --charged-seconds "$(( $(date +%s) - started + prior_seconds ))"
