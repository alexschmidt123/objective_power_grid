"""Development estimates, paired by prefix and reported separately by stage."""
import numpy as np


def profile_association(profiles, gates, groups, draws, gen):
    """Permutation test conditional on behavior policy, within this stage."""
    distances, indices = [], []
    for group in np.unique(groups):
        rows = np.flatnonzero(groups == group)
        if len(rows) >= 3:
            i, j = np.triu_indices(len(rows), 1)
            a, b = rows[i], rows[j]
            distances.extend(np.abs(profiles[a] - profiles[b]).mean(1))
            indices.extend(zip(a, b))
    if not indices:
        return None
    a, b = np.transpose(indices)
    distance = np.array(distances)
    def statistic(g):
        similarity = (g[a] * g[b]).sum(1)
        if similarity.std() < 1e-12 or distance.std() < 1e-12:
            return None
        return float(-np.corrcoef(distance, similarity)[0, 1])
    actual = statistic(gates)
    if actual is None:
        return None
    exceed = 0
    for _ in range(draws):
        perm = gates.copy()
        for group in np.unique(groups):
            loc = np.flatnonzero(groups == group)
            perm[loc] = gates[gen.permutation(loc)]
        exceed += statistic(perm) >= actual
    return dict(negative_correlation=actual, exploratory_one_sided_permutation_p=(1+exceed)/(1+draws))


def report(records, spec, methods):
    results = {"unit": "nats conditional on a development prefix under the frozen continuation",
               "stages": {}, "uncertainty": "paired prefix bootstrap stratified by behavior, each stage separately; one training seed"}
    m = spec["anchors"]
    for t in spec["stages"]:
        all_rows = [r for r in records if r["stage"] == t]
        rows = [r for r in all_rows if r["usable"]]
        stage = results["stages"][str(t)] = dict(requested=len(all_rows), usable=len(rows),
            excluded_low_ess=[r["case"] for r in all_rows if not r["usable"]],
            minimum_observed_ess=min(min(r["ess"]) for r in all_rows))
        if len(rows) < 2:
            continue
        groups = np.array([r["behavior"] for r in rows])
        stage["usable_by_behavior"] = {g:int((groups==g).sum()) for g in methods}
        gen = np.random.default_rng(spec["seed"] + t)
        blocks = [np.flatnonzero(groups == g) for g in np.unique(groups)]
        boot = np.concatenate([gen.choice(loc, (spec["bootstrap_draws"], len(loc))) for loc in blocks], axis=1)
        def estimate(v):
            low, high = np.quantile(v[boot].mean(1), [.025, .975])
            return dict(mean=float(v.mean()), case_ci95=[float(low), float(high)])
        selection, evaluation = [np.array([r["folds"][k]["mean"] for r in rows]) for k in range(2)]
        half = np.array([r["folds"][1]["half_inner_mean"] for r in rows])
        stage["mean_abs_inner_halving_difference"] = float(np.abs(half - evaluation).mean())
        stage["mean_abs_independent_fold_difference"] = float(np.abs(selection - evaluation).mean())
        ix = np.arange(len(rows))
        def selection_benefit(s, e):
            # Each history's choice and the common stage-only choice both use
            # the selection fold. Every reported value comes from the other fold.
            return estimate(e[ix, s.argmax(1)] - e[:, s.mean(0).argmax()])
        stage["context_vs_common_anchor"] = selection_benefit(selection[:, :m], evaluation[:, :m])
        stage["selected_anchor_counts"] = np.bincount(selection[:, :m].argmax(1), minlength=m).tolist()
        centered = evaluation[:, :m] - evaluation[:, :m].mean(1, keepdims=True)
        for j, method in enumerate(methods):
            offset = m + 6*j
            ev = evaluation[:, offset:offset+6]
            sel = selection[:, offset:offset+6]
            expert = ev[:, 2:]
            gate = np.array([r["weights"][j] for r in rows])
            weighted = (gate * expert).sum(1)
            chosen = expert[ix, sel[:, 2:].argmax(1)]
            stage[method] = dict(
                native=estimate(ev[:, 0]), native_minus_uniform_readout=estimate(ev[:, 0] - ev[:, 1]),
                expert_values=[estimate(column) for column in expert.T],
                gate_weighted_minus_equal_expert_value=estimate(weighted - expert.mean(1)),
                fusion_value_minus_weighted=estimate(ev[:, 0] - weighted),
                split_selected_expert_minus_native=estimate(chosen - ev[:, 0]),
                context_vs_common_expert=selection_benefit(sel[:, 2:], expert),
                mean_gate=gate.mean(0).tolist(),
                selected_expert_counts=np.bincount(sel[:, 2:].argmax(1), minlength=4).tolist(),
                profile_association=profile_association(centered, gate, groups, spec["permutations"], gen))
        stage["learned_minus_trained_uniform_first_action"] = estimate(evaluation[:, m] - evaluation[:, m+6])
    return results
