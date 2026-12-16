#!/bin/bash
#SBATCH -J v6-collab
#SBATCH -A jl3lab
#SBATCH -p gpu_p
#SBATCH --gres=gpu:H100:1
#SBATCH -n 1
#SBATCH -c 4
#SBATCH --mem=64G
#SBATCH -t 04:00:00
#SBATCH --array=0-7
set -euo pipefail
started=$(date +%s)
campaign=${1:?supply an empty campaign receipt directory}
cd "${SLURM_SUBMIT_DIR:?}"
i=${SLURM_ARRAY_TASK_ID:?}
case "$i" in 0|1|4|5) h=15;; 2|3|6|7) h=30;; *) exit 2;; esac
method=moe-sboed
if (( i%2 )); then method=moe-sboed-uniform; fi
estimator=spce
if (( i>=4 )); then estimator=variational_ba; fi
module load PyTorch/2.1.2-foss-2023a-CUDA-12.1.1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
root="$HOME/objective_power_grid/experiments"
bank="$root/_legacy_archive/temp_research_20261115/scratch_runs/moe_hec_v2_icml_20261109/evaluation"
cfg=configs/moe_sboed/v6/collaborative_soft.yaml
runner=(bash run.sh --moe-sboed-v6 --collaborative-soft)
prior_seconds=0
if [[ ${2:-} == --shared-feature-cycle || ${2:-} == --shared-feature-cycle-prefix15 || ${2:-} == --shared-feature-cycle-prefix15-10k || ${2:-} == --shared-feature-two-phase-10k ]]; then
    [[ $i == 0 || $i == 2 ]] || exit 2
    sha256sum --quiet -c "$campaign/source.sha256"
    read -r prior_seconds < "$campaign/preparation-seconds"
    module load tqdm/4.66.1-GCCcore-12.3.0 scikit-learn/1.3.1-gfbf-2023a
    cfg=configs/moe_sboed/v6/shared_feature_cycle_spce.yaml
    smoke=tools.tests.test_shared_feature_cycle
    if [[ $2 == --shared-feature-two-phase-10k ]]; then
        smoke=tools.tests.test_shared_feature_two_phase
        cfg="configs/moe_sboed/v6/shared_feature_two_phase_t${h}_spce_10k.yaml"
    elif [[ $2 == --shared-feature-cycle-prefix15-10k ]]; then
        if [[ $i == 0 ]]; then
            cfg=configs/moe_sboed/v6/shared_feature_cycle_t15_spce_10k.yaml
        else
            cfg=configs/moe_sboed/v6/shared_feature_cycle_prefix15_spce_10k.yaml
        fi
    elif [[ $2 == --shared-feature-cycle-prefix15 ]]; then
        [[ $i == 2 ]] || exit 2
        cfg=configs/moe_sboed/v6/shared_feature_cycle_prefix15_spce.yaml
    fi
    V6_TEST_DEVICE=cuda python3 -m unittest "$smoke" > "$campaign/smoke-$i.log" 2>&1
    runner=(python3 -m tools.moe_sboed.v6.shared_feature_cycle)
elif [[ ${2:-} == --joint-direct-spce || ${2:-} == --frozen-expert-gate || ${2:-} == --candidate-query-gate || ${2:-} == --zero-query-gate || ${2:-} == --separate-rl || ${2:-} == --interleaved-rl ]]; then
    if [[ ${2:-} == --interleaved-rl ]]; then
        (( i < 4 )) || exit 2
        cfg=configs/moe_sboed/v6/native_interleaved_rl_spce.yaml
        smoke=tools.tests.test_interleaved_rl
    elif [[ ${2:-} == --separate-rl ]]; then
        (( i < 4 )) || exit 2
        cfg=configs/moe_sboed/v6/native_separate_rl_spce.yaml
        smoke=tools.tests.test_separate_rl
    elif [[ ${2:-} == --zero-query-gate ]]; then
        (( i < 4 )) || exit 2
        cfg=configs/moe_sboed/v6/native_zero_query_gate_spce.yaml
        smoke=tools.tests.test_zero_query_gate
    elif [[ ${2:-} == --candidate-query-gate ]]; then
        [[ $i == 0 || $i == 2 ]] || exit 2
        cfg=configs/moe_sboed/v6/native_candidate_query_gate_spce.yaml
        smoke=tools.tests.test_candidate_design_queries
    elif [[ ${2:-} == --frozen-expert-gate ]]; then
        (( i < 4 )) || exit 2
        cfg=configs/moe_sboed/v6/native_frozen_expert_gate_spce.yaml
        smoke=tools.tests.test_frozen_expert_gate
    else
        [[ $i == 0 || $i == 2 ]] || exit 2
        cfg=configs/moe_sboed/v6/native_joint_direct_spce.yaml
        smoke=tools.tests.test_joint_direct_spce
    fi
    sha256sum --quiet -c "$campaign/source.sha256"
    read -r prior_seconds < "$campaign/preparation-seconds"
    module load tqdm/4.66.1-GCCcore-12.3.0 scikit-learn/1.3.1-gfbf-2023a
    V6_TEST_DEVICE=cuda python3 -m unittest "$smoke" > "$campaign/smoke-$i.log" 2>&1
    runner=(python3 -m tools.moe_sboed.v6.joint_direct_spce)
    if [[ ${2:-} == --candidate-query-gate ]]; then
        runner=(python3 -m tools.moe_sboed.v6.candidate_query_gate)
    elif [[ ${2:-} == --zero-query-gate ]]; then
        runner=(python3 -m tools.moe_sboed.v6.zero_query_gate)
    elif [[ ${2:-} == --separate-rl || ${2:-} == --interleaved-rl ]]; then
        runner=(python3 -m tools.moe_sboed.v6.separate_rl)
    fi
elif [[ ${2:-} == --joint8k ]]; then
    [[ $i == 2 || $i == 3 ]] || exit 2
    cfg=configs/moe_sboed/v6/collaborative_soft_t30_joint8k.yaml
elif [[ ${2:-} == --design-contribution ]]; then
    [[ $i == 2 ]] || exit 2
    cfg=configs/moe_sboed/v6/collaborative_soft_t30_design_contribution_8k.yaml
elif [[ ${2:-} == --remaining-entropy ]]; then
    [[ $i == 2 ]] || exit 2
    cfg=configs/moe_sboed/v6/collaborative_soft_t30_remaining_entropy_8k.yaml
elif [[ ${2:-} == --prefix15 ]]; then
    [[ $i == 2 || $i == 3 ]] || exit 2
    cfg=configs/moe_sboed/v6/collaborative_soft_t30_prefix15_8k.yaml
elif [[ ${2:-} == --expert-tasks-8k ]]; then
    [[ $i == 2 || $i == 3 ]] || exit 2
    cfg=configs/moe_sboed/v6/collaborative_soft_t30_expert_tasks_8k.yaml
elif [[ ${2:-} == --uniform-design-episodes ]]; then
    [[ $i == 0 || $i == 2 ]] || exit 2
    sha256sum --quiet -c "$campaign/source.sha256"
    read -r prior_seconds < "$campaign/prior-seconds-$i"
    [[ $prior_seconds =~ ^[0-9]+$ ]]
    module load tqdm/4.66.1-GCCcore-12.3.0 scikit-learn/1.3.1-gfbf-2023a
    V6_TEST_DEVICE=cuda python3 -m unittest tools.tests.test_uniform_design_episodes > "$campaign/smoke-$i.log" 2>&1
    cfg=configs/moe_sboed/v6/collaborative_shared_features_uniform_design.yaml
elif [[ ${2:-} == --crossfit-credit ]]; then
    [[ $i == 0 || $i == 2 ]] || exit 2
    sha256sum --quiet -c "$campaign/source.sha256"
    module load tqdm/4.66.1-GCCcore-12.3.0 scikit-learn/1.3.1-gfbf-2023a
    V6_TEST_DEVICE=cuda python3 -m unittest tools.tests.test_crossfit_entropy_credit > "$campaign/smoke-$i.log" 2>&1
    cfg=configs/moe_sboed/v6/collaborative_shared_features_crossfit_credit.yaml
elif [[ ${2:-} == --task-initialized-routing || ${2:-} == --shared-feature-coordination || ${2:-} == --action-discrimination || ${2:-} == --quadratic-routing || ${2:-} == --prospective-tasks ]]; then
    (( i < 4 )) || exit 2
    sha256sum --quiet -c "$campaign/source.sha256"
    module load tqdm/4.66.1-GCCcore-12.3.0 scikit-learn/1.3.1-gfbf-2023a
    if [[ $2 == --prospective-tasks ]]; then
        cfg=configs/moe_sboed/v6/collaborative_prospective_tasks.yaml
        smoke=tools.tests.test_prospective_expert_tasks
    elif [[ $2 == --quadratic-routing ]]; then
        cfg=configs/moe_sboed/v6/collaborative_quadratic_routing.yaml
        smoke=tools.tests.test_quadratic_routing
    elif [[ $2 == --action-discrimination ]]; then
        cfg=configs/moe_sboed/v6/collaborative_action_discrimination.yaml
        smoke=tools.tests.test_action_discrimination
    elif [[ $2 == --shared-feature-coordination ]]; then
        cfg=configs/moe_sboed/v6/collaborative_shared_features.yaml
        smoke=tools.tests.test_shared_feature_coordination.SharedFeatureCoordination.test_direct_spce_train_and_control
    else
        cfg=configs/moe_sboed/v6/collaborative_task_init_effect_router.yaml
        smoke=tools.tests.test_task_initialized_v6.TaskInitializedTests.test_direct_pair
    fi
    V6_TEST_DEVICE=cuda python3 -m unittest "$smoke" > "$campaign/smoke-$i.log" 2>&1
elif [[ ${2:-} == --single-phase-8k ]]; then
    (( i < 4 )) || exit 2
    cfg="configs/moe_sboed/v6/collaborative_soft_t${h}_single_phase_8k.yaml"
elif [[ -n ${2:-} ]]; then
    (( i >= 4 )) || exit 2
    cfg=configs/moe_sboed/v6/collaborative_soft_ba_coverage.yaml
    prior_id=$(cut -d';' -f1 "$2/array.job")
    state=$(cat "$(cat "$2/full-$i")/status.json")
    python3 -c 'import json,sys; assert json.loads(sys.argv[1])["status"]=="BA_validation_failed"' "$state"
    prior_seconds=$(sacct -XnP -j "${prior_id}_$i" -o ElapsedRaw)
    [[ $prior_seconds =~ ^[1-9][0-9]*$ ]] || exit 2
    printf '%s %s\n' "${prior_id}_$i" "$prior_seconds" > "$campaign/prior-charge-$i"
fi
args=(--config "$cfg" --method "$method" --horizon "$h" --estimator "$estimator" --experiments "$root" --bank-dir "$bank")
"${runner[@]}" "${args[@]}" --profile --receipt "$campaign/profile-$i"
charged=$(( $(date +%s) - started + prior_seconds ))
# Fresh process and RNG state for training. Both processes use this one H100 allocation.
python3 - "$campaign" "$i" "$charged" "$cfg" <<'PY'
from pathlib import Path
import json, math, sys, yaml
campaign, index, charged, config = sys.argv[1:]
directory = Path(campaign)
cfg = yaml.safe_load(Path(config).read_text())
profile = Path((directory/f'profile-{index}').read_text().strip())
estimate = json.loads((profile/'profile.json').read_text())['projected_seconds']
remaining = cfg['max_allocation_seconds'] - int(charged) - cfg['evaluation_reserve_seconds']
if not math.isfinite(estimate) or estimate <= 0 or estimate > remaining:
    with (directory/f'budget-stop-{index}.json').open('x') as f:
        json.dump(dict(status='profile_exceeds_budget', training_estimate=estimate,
                       available_training_seconds=remaining, profile_charge_seconds=int(charged)), f)
    sys.exit(3)
PY
exec "${runner[@]}" "${args[@]}" --charged-seconds "$charged" --receipt "$campaign/full-$i"
