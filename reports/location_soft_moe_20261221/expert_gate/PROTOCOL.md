# Expert-response routing for sequential location finding

## Question

Does changing the weights based on the observed history and the four current expert outputs increase terminal EIG beyond a learned schedule indexed by decision step alone? This comparison follows the [frozen routing diagnosis](../history/ROUTING.md). It keeps the ordered history encoder, four expert networks, decoder, action map and terminal objective. Each fit starts from scratch. We reuse the completed [uniform and full Soft MoE references](../history/RESULTS.md).

## Model

All experts receive the complete current history encoding h. This is the exact algebraic reduction of uniform dispatch in the centered-prefix architecture. Each independently initialized expert produces a normalized 128-dimensional feature vector fᵢ. At step t the learned four-way weights are

- **Stage-only** uses softmax over four trainable logits bₜ.
- **Adaptive** uses softmax over bₜᵢ + (LayerNorm(h) W) · fᵢ / √128.

The shared decoder consumes the weighted sum of features. Gradients flow through the expert features as both keys and values and back through the history query. Both arms start with zero logits, exactly 0.25 per expert. No external label assigns roles. All parameters learn jointly from terminal sPCE, with no RL agent, teacher, fine-tuning or inherited policy. The gate is an application of [scaled dot-product attention, section 3.2.1](https://arxiv.org/abs/1706.03762) to expert features. Fixing input dispatch makes this an output-gating experiment. The full [Soft MoE layer](https://arxiv.org/abs/2308.00951) remains a separate reference.

The adaptive gate uses 16,504 parameters and the step table uses 120. The shared components have identical initialization. The step-only arm can still adapt its actions to observations through the encoder and experts. Only its routing weights are constant across episodes at a given step. The arms differ in parameter count, so a positive result would motivate a capacity-matched follow-up.

## Evaluation plan

Train only the two T=30, 16k, seed-101 arms. Use 20,000 updates of 2,000 episodes, 16,000 independent contrasts per episode, the locked simulator, two normal-prior sources, observation SD 0.5 and the same feasible square. Use the final checkpoint. Development checks use 128 distinct cases with a million prior contrasts at 1k, 6k, 14k and 20k updates. No checkpoint selection or tuning uses the primary bank.

The primary endpoint is the paired difference in terminal sPCE in nats between adaptive and separately trained step-only routing. Also report adaptive minus independently trained uniform and adaptive minus the previous full Soft MoE. All use the original T=30 evaluation with 2,000 shared cases, 1,000,000 contrasts, the frozen scorer, and the true parameter exactly once. The collector checks the bank, scorer, protocol, step counts and reference checkpoint digests. Report paired case SEs. One seed does not establish robustness to training randomness.

Treat a gain over both step-only and uniform, with paired uncertainty supporting a positive difference, as evidence for adaptive routing on this seed. Report the actual differences even when negative. A higher weight variance alone does not demonstrate usefulness. Supplemental checks replay the same checkpoint under forced 0.25 weights, shuffling across episodes, fixed averages per step from 512 separate calibration cases, and inherited paths E1–E4. These are inference-only diagnostics. The shuffled gate should leave the step-only arm unchanged.

## Costs and reproduction

Each job includes GPU verification, an independently initialized disposable profile, training, scoring and inference controls, under a 19 h 59 min Slurm allocation on one H100. The profile is discarded. The application does not stop at a four-hour reference. The worker records preparation, synchronized training and evaluation, CPU use, maximum RSS, and 15-second samples of GPU utilization and memory. Report GPU-synchronized batch-one final-design and full-episode medians separately from batch-16 throughput. The controls time calibration separately. Earlier fits, all diagnostic and preparation work, and any failures are separate costs.

[Adaptive config](../../../configs/moe_sboed/v6/expert_gate_adaptive_16k.yaml) · [Stage config](../../../configs/moe_sboed/v6/expert_gate_stage_16k.yaml) · [Source](../../../src/research/moe_sboed/v6/expert_gate.py) · [Input hashes](inputs.sha256) · [Training script](../../../scripts/slurm/location_expert_gate.sbatch)
