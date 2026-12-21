# MoE-sBOED with differentiable Soft MoE

This implementation shares a policy architecture across sequential design problems. Each application supplies observed inputs, feasibility constraints, physics, noise, a prior and an objective estimator. Each experiment learns its own weights from scratch. The current training entry point is for location finding.

## One decision after t observations

```mermaid
flowchart TD
    H["Completed pairs (design, observation) in this episode"] --> X["Shared pair encoder + stage embedding"]
    P["Empty history"] --> X
    X --> S["Normalized similarity to four learned slot vectors"]
    S --> D["Dispatch D · softmax over observed pairs"]
    S --> C["Combine C · softmax over experts"]
    X --> Z["Four slot inputs DᵀX"]
    D --> Z
    Z --> E1["MLP 1"]
    Z --> E2["MLP 2"]
    Z --> E3["MLP 3"]
    Z --> E4["MLP 4"]
    E1 --> F["Stack the four output features F"]
    E2 --> F
    E3 --> F
    E4 --> F
    F --> Y["Pool mean(CF) over pairs"]
    C --> Y
    Y --> A["Shared decoder → feasible next design"]
    A --> O["Apply design and observe response"]
    O -->|"append until T"| H
    O -->|"training only, after T"| L["Terminal sPCE loss"]
```

The policy never receives latent truth, simulator state, unseen observations, future noise or prior contrasts. Each episode is routed independently. No padding is used. At t = 0 the stage embedding alone is the single input token. At t = 1 only one pair is available. Dispatch then gives every expert the same input, while the four MLPs and their combination can already differ. With two or more pairs, experts can also receive different summaries of history.

| Operation | Implementation per episode |
|---|---|
| Input | Concatenate the benchmark's encoded design and scaled observation. Location uses (x₁/4, x₂/4, y/3). |
| Token encoder | Linear d → 128, ReLU, Linear 128 → 128, plus learned stage vector eₜ. For ordered histories apply SiLU to the sum with a learned position vector for each completed pair. |
| Scores | X has m = max(1,t) rows. L = s normalize_rows(X) normalize_columns(Φ), with Φ of shape 128 × 4. Normalize by sqrt(sum of squares + 10⁻⁶). Initialize Φ with variance-corrected truncated LeCun normal and s = 1. |
| Dispatch | Dᵢⱼ = exp(Lᵢⱼ) / Σₖ exp(Lₖⱼ). Slot j receives Σᵢ Dᵢⱼ Xᵢ. Each column sums to one. |
| Experts | Four independent MLPs, one slot each. Linear 128 → 128, ReLU, Linear 128 → 128, ReLU, LayerNorm without affine parameters. Stack features as F of shape 4 × 128. All four execute every step. |
| Combine | Cᵢⱼ = exp(Lᵢⱼ) / Σₖ exp(Lᵢₖ). Each row sums to one. Compute mean(C) F, exactly equal to mean(C F) by linearity. The four displayed weights are column means of C. They do not summarize dispatch. |
| Decoder | Linear 128 → 32, ReLU, Linear 32 → action dimension. The benchmark maps these scores into a feasible design. Location uses −4 + 8 sigmoid(score) per coordinate. |

The four experts have different initialization seeds and identical capacity. They have no fixed labels, auxiliary tasks or guaranteed specialization. The decoder maps features to actions. Only the router calculates attention weights. No REINFORCE gate, critic, teacher, posterior network, inherited weights or fine-tuning is used.

## What is shared across applications

| Application | History | Output and constraints | Evidence in this study |
|---|---|---|---|
| Location finding | Exchangeable design–measurement pairs | Two coordinates inside [−4,4]² | Trajectory and gradient tests at T = 15 and 30. Four training jobs submitted. |
| SIR ODE | Ordered observation times and measured responses | One time with minimum separation and horizon feasibility | Synthetic feedback using the SIR benchmark at T = 5. |
| IEEE 9 and 14 | Ordered probe durations and responses | One duration with separation and remaining time constraints | Synthetic feedback using configured bounds and the Grid feasibility function at T = 3. No CUDA simulator run. |

Use [SequentialSoftMoE and BenchmarkSoftMoE](../../src/research/moe_sboed/v6/soft_moe.py) to change input and output dimensions. Ordered problems retain position before pooling, even in uniform mode. The policy accepts continuous actions via the existing benchmark interface. Other applications still need a valid simulator derivative or gradient estimator and their own evaluation protocol. SIR and grid training performance remains untested.

## Learning and ablation

The sole loss is negative terminal sequential prior contrastive estimation (sPCE), a lower bound on full-horizon EIG. For each parameter draw (including true draw 0), let ℓₖ be the sum of log likelihoods along the same observed trajectory. The per-episode score in nats is ℓ₀ − logsumexp(ℓ₀,…,ℓₖ) + log(K+1), with K prior contrasts and exactly one positive. Differentiate through the complete simulated trajectory, designs, decoder, expert functions and both routing softmax operations. Joint Adam updates begin at step one.

- **moe-sboed** learns the 512 slot-vector entries and one scalar jointly with the encoder, stage embeddings, four experts and decoder. Initial weights depend on the input and need not be equal.
- **moe-sboed-uniform** trains independently from identical initial non-router weights and paired exogenous random streams. It creates no router parameters. Dᵢⱼ = 1/m, Cᵢⱼ = 1/4 throughout training and inference. Every expert sees the same mean input. Its learned nonlinear transform can differ. This comparison jointly tests learned dispatch and combination.
- **Inference controls** keep the trained full checkpoint. Force both matrices uniform, shift both across episodes in each 16-case batch, or use one dispatched expert and the shared decoder (moe-sboed-e1 through e4). These measure sensitivity, with possible distribution shift. They do not represent independent training. The shifted control deliberately breaks the routing–history association. The primary policy never mixes episodes.

A positive paired full-minus-uniform difference supports adaptive routing for that seed. A positive full-minus-shifted difference provides further evidence of useful history dependence. A nonzero gradient or varying weights by themselves show only that routing operates. If both policies are weak, investigate the common history representation, objective saturation and optimization. If uniform wins, learned routing did not help in this comparison. The two-arm experiment cannot uniquely attribute a gap to dispatch versus combination or establish superiority over a capacity-matched dense policy.

## Location study

Seed 101, two normal-prior sources, noise σ = 0.5, horizons 15 and 30. Each arm targets 20,000 updates with 2,000 trajectories and 8,000 prior contrasts per trajectory. The training score is bounded above by log(8001) ≈ 8.987 nats. Near saturation, gradients can weaken. This ceiling applies to the training bound. It does not impose that ceiling on a separate evaluation with more contrasts. Validation uses 128 cases and 2,000 contrasts for monitoring only. The scheduled terminal checkpoint is the sole primary checkpoint.

At T = 30 use the frozen original bank and scorer. T = 15 uses the registered view of the same bank. Report 2,000 terminal scores using 1,000,000 prior contrasts (upper limit log(1000001) ≈ 13.816 nats), plus case MCSE and paired case SE from within-case differences. The T = 30 target of 13 nats is unverified. One seed cannot quantify training-seed variation. The comparison with historical V2, DAD, vsOED and continuation checkpoints requires separate checkpoint and reproduction evidence. No historical policy was used to initialize these policies.

Each job requests one H100, four CPUs and 64 GB RAM for up to four hours including preparation, profiling, training, validation, scoring and diagnostics. A 600-second reserve protects evaluation. A budget stop is incomplete. The profiler discards its optimizer steps and the actual training initializes again. Report profiling and setup separately, include all attempted runs and keep failed checks in the study record. The job records GPU samples every 15 seconds, peak allocated GPU bytes, CPU model, process time and maximum RSS. Equal schedules alone do not establish equal compute.

CUDA-synchronized timing separates the training loop including checkpointing and validation, rollout of 16 episodes per batch including simulated observations, and contrast scoring. Batch-one tests report medians over 32 episodes after one warm-up. Last-design latency excludes the response. Episode latency includes responses and history updates, excluding initialization and contrast scoring. No end-to-end hardware timing for real physical measurements is implied. See [submission and reproducibility notes](../../reports/location_soft_moe_20261221/SUBMISSION.md).

## Design sources

[Puigcerver et al., ICLR 2024, Algorithm 1 and normalization](https://proceedings.iclr.cc/paper_files/paper/2024/file/79fea214543ba263952ac3f4e5452b14-Paper-Conference.pdf) and [Google Research V-MoE](https://github.com/google-research/vmoe/blob/main/vmoe/projects/soft_moe/router.py#L33-L96) supply the two softmax operations and normalized scores. [Foster et al., DAD](https://proceedings.mlr.press/v139/foster21a/foster21a.pdf#page=6) motivates exchangeable pair encoding and differentiating the contrastive objective. [Shen et al., vsOED](https://arxiv.org/pdf/2306.10430#page=6) describes terminal and incremental information rewards. The four experts, single slot per expert, stage embedding, ordered variant, mean readout and paired uniform control are choices for this project. These papers do not establish an EIG improvement for this adaptation.
