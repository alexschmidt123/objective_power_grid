#!/bin/bash
# Launch one experiment with an explicit config. Results go under experiments/.
#   bash run.sh --config configs/power_grid/ieee9_research_eig.yaml --method dad
# Pipeline stages also source this file for shared helpers.
# --- shared env / helpers (also used when this file is sourced) ---
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
# Prefer conda env mocu_optimized without hardcoding a user home.
# If that env is already active, leave PATH alone; otherwise prepend a
# standard install location so both workstations work without `conda activate`.
_prepend_mocu_optimized() {
    local bin candidates=()
    if [[ -n "${CONDA_DEFAULT_ENV:-}" && "${CONDA_DEFAULT_ENV}" != "base" && -x "${CONDA_PREFIX:-}/bin/python3" ]]; then
        return 0
    fi
    candidates+=(
        "${HOME}/miniconda3/envs/mocu_optimized/bin"
        "${HOME}/anaconda3/envs/mocu_optimized/bin"
        "${HOME}/miniforge3/envs/mocu_optimized/bin"
        "${HOME}/mambaforge/envs/mocu_optimized/bin"
    )
    if [[ -n "${CONDA_PREFIX:-}" ]]; then
        candidates+=("$(dirname "${CONDA_PREFIX}")/mocu_optimized/bin")
    fi
    if [[ -n "${CONDA_EXE:-}" ]]; then
        candidates+=("$(dirname "$(dirname "${CONDA_EXE}")")/envs/mocu_optimized/bin")
    fi
    for bin in "${candidates[@]}"; do
        if [[ -n "$bin" && -x "${bin}/python3" ]]; then
            export PATH="${bin}:${PATH}"
            return 0
        fi
    done
    return 0
}
_prepend_mocu_optimized
unset -f _prepend_mocu_optimized
export PYTHONPATH="${ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

EXPERIMENT_TYPE_DEFAULT="eig_based"
DEFAULT_STEP_NUMBER=3
DEFAULT_N_OBS=0
DEFAULT_NOISE_SIGMA=0.005
DEFAULT_SEED=101
# Publication training RNGs (sweep cartesian axis). Bank θ uses yaml
# train_seed/test_seed; this is the policy-training seed only.
DEFAULT_SEEDS="101,202,303"
DEFAULT_EVAL_SEEDS="1001,1002,1003,1004,1005"

validate_experiment_type() {
    local t="${1,,}"
    t="${t//-/_}"
    case "$t" in
        cost_utility|eig_based)
            echo "$t"
            return 0
            ;;
        *)
            echo "Invalid --experiment_type: $1 (allowed: cost_utility|eig_based)" >&2
            return 1
            ;;
    esac
}

METHODS_HELP="dad, rl_sboed, moe_sboed, myopic, fixed, random, matched_dense, step_dad (comma-separated for multiple)"

# Resolve evaluate/train method keys via Python (honours config + comma lists).
resolve_experiment_method_keys() {
    local config="$1"
    local t="$2"
    local n_obs="$3"
    local sigma="$4"
    local method_filter="${5-}"
    python3 -c '
import sys
from src.experiment import load_experiment_config
from src.context import methods_from_args

cfg = load_experiment_config(
    sys.argv[1],
    step_number=int(sys.argv[2]),
    n_obs=int(sys.argv[3]),
    noise_sigma=float(sys.argv[4]),
)
method_filter = sys.argv[5] if len(sys.argv) > 5 and sys.argv[5] else None
for key in methods_from_args(cfg, method_filter):
    print(key)
' "$config" "$t" "$n_obs" "$sigma" "$method_filter"
}

resolve_training_method_keys() {
    local config="$1"
    local t="$2"
    local n_obs="$3"
    local sigma="$4"
    local method_filter="${5-}"
    python3 -c '
import sys
from src.experiment import load_experiment_config
from src.context import methods_from_args, training_method_keys

cfg = load_experiment_config(
    sys.argv[1],
    step_number=int(sys.argv[2]),
    n_obs=int(sys.argv[3]),
    noise_sigma=float(sys.argv[4]),
)
method_filter = sys.argv[5] if len(sys.argv) > 5 and sys.argv[5] else None
eval_keys = methods_from_args(cfg, method_filter)
for key in training_method_keys(eval_keys):
    print(key)
' "$config" "$t" "$n_obs" "$sigma" "$method_filter"
}

# Tee all stdout/stderr to <result_dir>/logs/run_log.log (idempotent for nested scripts).
start_run_logging() {
    if [[ -n "${RUN_LOG_ACTIVE:-}" ]]; then
        return 0
    fi
    local result_dir="${1:-}"
    if [[ -z "$result_dir" ]]; then
        echo "start_run_logging: result directory required" >&2
        return 1
    fi
    result_dir="$(printf '%s' "$result_dir" | tr -d '\r' | sed 's/[[:space:]]*$//')"
    mkdir -p "${result_dir%/}/logs"
    export RUN_LOG_FILE="${result_dir%/}/logs/run_log.log"
    : > "${RUN_LOG_FILE}"
    export RUN_LOG_ACTIVE=1
    exec > >(tee -a "${RUN_LOG_FILE}") 2>&1
    echo "Log file: ${RUN_LOG_FILE}"
}

# Sourced by sweep_run.sh / scripts/*.sh — setup only.
if [[ "${BASH_SOURCE[0]}" != "$0" ]]; then
    return 0
fi

# Current project entry boundary; archived workflows cannot enter active dispatch.
for _scope_arg in "$@"; do
    if [[ "$_scope_arg" == "--list-current-methods" ]]; then
        exec python3 -m src.research.project_scope list
    fi
done
python3 -m src.research.project_scope guard -- "$@" || return 2 2>/dev/null || exit 2
_scope_args=()
for _scope_arg in "$@"; do
    if [[ "$_scope_arg" == "--moe-sboed-v1" ]]; then
        _scope_args+=("--deepseek-sboed")
    else
        _scope_args+=("$_scope_arg")
    fi
done
for _scope_arg in "${_scope_args[@]}"; do
    case "$_scope_arg" in
        --staged-diagnostic) exec python3 -m tools.moe_sboed.v6.staged_diagnostic "${_scope_args[@]}" ;;
        --staged-information) exec python3 -m tools.moe_sboed.v6.staged_training "${_scope_args[@]}" ;;
    esac
    if [[ "$_scope_arg" == "--independent-information" ]]; then
        exec python3 -m tools.moe_sboed.v6.independent_information "${_scope_args[@]}"
    fi
    if [[ "$_scope_arg" == "--history-sac" ]]; then
        exec python3 -m tools.moe_sboed.v6.history_sac_study "${_scope_args[@]}"
    fi
    if [[ "$_scope_arg" == "--information-split-study" ]]; then
        exec python3 -m tools.moe_sboed.v6.information_split_study "${_scope_args[@]}"
    fi
    if [[ "$_scope_arg" == "--level2-feasibility" ]]; then
        exec python3 -m tools.moe_sboed.v6.level2_pilot "${_scope_args[@]}"
    fi
    if [[ "$_scope_arg" == "--location-baselines" ]]; then
        exec python3 -m src.research.location_baseline_study "${_scope_args[@]}"
    fi
    if [[ "$_scope_arg" == "--moe-sboed-v6" ]]; then
        for arg in "${_scope_args[@]}"; do
            if [[ "$arg" == "--predictive-innovation" ]]; then
                exec python3 -m tools.moe_sboed.v6.predictive_innovation "${_scope_args[@]}"
            fi
            if [[ "$arg" == "--native-collaborative" ]]; then
                exec python3 -m tools.moe_sboed.v6.native_collaborative "${_scope_args[@]}"
            fi
            if [[ "$arg" == "--collaborative-soft" ]]; then
                exec python3 -m tools.moe_sboed.v6.collaborative_soft "${_scope_args[@]}"
            fi
            if [[ "$arg" == "--soft-mixture-audit" ]]; then
                exec python3 -m tools.moe_sboed.v6.soft_mixture_audit "${_scope_args[@]}"
            fi
            if [[ "$arg" == "--routing-specialization" ]]; then
                exec python3 -m tools.moe_sboed.v6.routing_specialization "${_scope_args[@]}"
            fi
            if [[ "$arg" == "--observed-region-audit" ]]; then
                exec python3 -m tools.moe_sboed.v6.observed_region_audit "${_scope_args[@]}"
            fi
            if [[ "$arg" == "--decision-region-audit" ]]; then
                exec python3 -m tools.moe_sboed.v6.decision_region_audit "${_scope_args[@]}"
            fi
            if [[ "$arg" == "--routing-diagnostic" ]]; then
                exec python3 -m tools.moe_sboed.v6.routing_diagnostic "${_scope_args[@]}"
            fi
            if [[ "$arg" == "--evaluate" ]]; then
                exec python3 -m src.research.moe_sboed.v6.evaluate "${_scope_args[@]}"
            fi
        done
        exec python3 -m src.research.moe_sboed.v6.train "${_scope_args[@]}"
    fi
    if [[ "$_scope_arg" == "--deepseek-sboed" ]]; then
        exec python3 -m src.research.deepseek_sboed_experiment "${_scope_args[@]}"
    fi
    if [[ "$_scope_arg" == "--current-moe-evaluate" ]]; then
        exec python3 -m src.research.current_moe_evaluation "${_scope_args[@]}"
    fi
done
unset _scope_arg _scope_args


set -euo pipefail
exec python3 -m src.online_cli "$@"
