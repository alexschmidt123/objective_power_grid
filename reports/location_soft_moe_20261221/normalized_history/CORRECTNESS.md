# Normalized Soft MoE for sequential location finding

The candidate uses the ordered sBOED history encoder and the normalized Soft MoE router. It makes one feasible design from the newest output token. The router uses observed history. It never receives the true source locations, future observations, a predicted reward or a comparison to uniform. The ongoing [key gradient study](../key_gradient/PROTOCOL.md) continues unchanged and evaluates a different gate.

## What comes from the papers

[Puigcerver et al., ICLR 2024, equations 1–2, Section 2.3 and Table 2](https://arxiv.org/pdf/2308.00951) learn one score per token and expert slot. Dispatch normalizes over tokens, and combination normalizes over slots. Their vision ablations motivate two one-sided controls in addition to full and uniform routing. Their performance numbers concern image classification. They provide no bound on sequential EIG.

[Google Research's V-MoE implementation](https://github.com/google-research/vmoe/blob/main/vmoe/projects/soft_moe/router.py) normalizes scores using the inverse square root of the sum of squares plus 1e−6. We follow that numerical convention. The paper's Algorithm 2 instead adds epsilon after the square root. We use the project's PyTorch implementation with four slots, one per expert, a LeCun-style truncated normal router initialization, and an initial learnable scale of one. This gives input-dependent weights from initialization. The uniform benchmark alone has both matrices fixed. All models keep identical non-router initialization within a seed.

[Muqeeth et al., SMEAR](https://arxiv.org/abs/2306.03745) form a single expert by interpolating parameters. Our policy combines the outputs of distinct nonlinear experts. Mixing parameters would change the model being tested.

## From an observed history to a design

For decision t, the existing history encoder produces states H for prefixes of lengths zero through t−1. It forms each input token as Xᵢ = H_last + Hᵢ − mean(H). This centering and the last-token readout are sBOED adaptations. Uniform dispatch therefore sends the complete current history state to each expert.

1. Compute L = scale × normalize(X) @ normalize(Φ). Normalize each 128-dimensional token and each column of Φ. The shared matrix has shape 128 × 4. Including scale, the router has 513 parameters.
2. Compute D by applying softmax down the token axis of L. Each expert receives the corresponding row of DᵀX. These are weighted sums of the original input tokens.
3. Each independently initialized expert returns a feature vector. Compute C by applying softmax across the four slots of the same L. Mix the features using the last row of C, then apply the existing decoder and feasibility map.
4. Differentiate terminal sPCE through the simulator, all actions, both routing paths, encoder, experts and decoder. No key gradient is detached. The detached records returned by the policy are diagnostics only.

The earlier [history policy](../history/RESULTS.md) used layer-normalized tokens and zero-initialized unnormalized routing columns. The [output gate](../expert_gate/PROTOCOL.md) fixed dispatch and used expert responses for routing. This candidate reuses the [first normalized router](../../../src/research/moe_sboed/v6/soft_moe.py) while retaining the ordered history encoder.

## Fixed experimental arms

| Configuration | Dispatch | Combination |
|---|---|---|
| full | Learned | Learned |
| dispatch | Learned | Equal |
| combine | Equal | Learned |
| uniform | Equal | Equal |

Each configuration is fixed before training. There is no performance-dependent switch. The independent uniform model has no router parameters. Retain forced uniform, shuffled routing and individual experts exclusively as offline checkpoint diagnostics. No performance claim follows from these interventions.

## Reproducing the checks

From the main project on Sapelo2 with the existing runtime archive, use `sbatch scripts/slurm/location_normalized_history_check.sbatch 101 102 103 104 105`. The script builds a disposable runtime per seed, exercises the new entry point via `bash run.sh` with help, and tests synthetic trajectories at T=15 and T=30. It does not open the primary bank, train a complete model or write a checkpoint. [Check source](../../../scripts/checks/normalized_history.py) and [input hashes](inputs.sha256).

The checks calculate the full output sequence independently and compare its newest token, routing weights, slots and parameter gradients with the policy. They also check episode isolation, shared initialization, agreement with the previous uniform trajectories, the terminal score and gradients against an explicit likelihood calculation with 16,000 contrasts and one positive truth, and one small disposable optimizer step per configuration.

## Check results

Sapelo2 CPU job 51288675 on ra1-22 passed 40 combinations of seeds 101–105, horizons 15 and 30, and the four modes. Maximum absolute terminal sPCE error against explicit summation was 5.33e−15 nats. The largest parameter gradient difference was 1.28e−13. Total allocation was 109 seconds on one core, including setup. The five Python checks used 87–98% CPU and at most 788,052 KiB RSS. LabPC separately passed all eight seed-101 combinations in 4.43 seconds of Python wall time with 93% CPU and 956,976 KiB peak RSS.

These are CPU correctness checks. No GPU fit, generalization result, throughput claim or primary EIG estimate is associated with this candidate. The project target remains paired terminal sPCE over seeds 101–105 under the frozen protocol. Compare against independently trained uniform, reuse compatible completed uniform fits, and report paired case uncertainty separately from training-seed uncertainty.
