# Location finding with an ordered history encoder and Soft MoE

Sapelo2 accepted eight independent seed-101 jobs at 07:15 Central on 21 December 2026. The [earlier diagnosis](../paired/DIAGNOSIS.md) motivates this revision. Improvement over the independently trained uniform policy and the 13-nat goal both remain open.

| T | Training contrasts per episode | moe-sboed | moe-sboed-uniform |
|---|---|---|---|
| 30 | 8,000 | 51238405 | 51238406 |
| 30 | 16,000 | 51238407 | 51238408 |
| 15 | 8,000 | 51238409 | 51238410 |
| 15 | 16,000 | 51238411 | 51238412 |

## What changed

1. A shared 128-wide, two-layer ReLU encoder sees the decision stage and the ordered, padded design and observation history. For each completed prefix i, it computes hᵢ using only measurements already available. The empty prefix has its own stage. Location finding uses the original measurement units. Other applications supply their own tokens and feasibility map.
2. At decision t+1, use Xᵢ = hₜ + (hᵢ − meanⱼ hⱼ) for i from 0 through t. Every expert receives the current history plus a learned adjustment from earlier prefixes. When dispatch is uniform, its input reduces exactly to hₜ. This centering is a project design choice.
3. The router computes L = LayerNorm(X) Φ with a trainable 128 × 4 matrix initialized to zero. Softmax across prefixes gives dispatch D. Softmax across experts gives combination C. The slots DᵀX enter four independently seeded 128 → 128 → 128 ReLU experts with non-affine output normalization. Only the current decision row Cₜ mixes the responses. A shared 128 → 32 → action head and the benchmark feasibility map produce the next design.
4. The [published Soft MoE layer, Algorithm 1](https://arxiv.org/pdf/2308.00951) supplies the two softmax operations and expert computation. The history representation, normalization, zero start and decision readout are adaptations for sequential design. No labels assign roles. There is no RL agent, teacher, critic, pretraining, continuation or fine-tuning.
5. Both arms start with the same expert parameters, input summaries, weights of 0.25 and actions. The full arm learns the encoder, experts, decoder and routing matrix jointly from terminal sPCE. The separately trained uniform arm has no router parameters. It fits all shared components from scratch. Forced-uniform, shuffled and single-expert tests on a learned checkpoint remain inference-only diagnostics.

## Verification and evaluation

The [implementation](../../../src/research/moe_sboed/v6/history_soft_moe.py) and [source hashes](inputs.sha256) are separate from the archived experiments. LabPC passed the explicit forward tests. Sapelo2 CPU job [51238259](test-51238259.log) passed both horizons and contrast widths in 40 allocated seconds. The maximum score error was 4.0 × 10⁻¹⁵ and maximum absolute parameter-gradient error was 5.7 × 10⁻¹⁴ against independent likelihood summation. Both routing operations had nonzero gradients at initialization. At T=30 and 16k the isolated dispatch and combine gradient norms were 0.217 and 17.21 on four disposable cases. This imbalance warrants checking whether both paths learn. It is not a performance estimate. Disposable one-update tests changed the learned weights across episodes while uniform stayed fixed. No state was retained.

Each [training job](../../../scripts/slurm/location_soft_moe_history.sbatch) runs CUDA verification and a disposable profile, then initializes afresh for 20,000 updates of 2,000 episodes. Development checks use 128 separate cases with one million contrasts at updates 1,000, 6,000, 14,000 and 20,000. The primary score uses the final checkpoint, the frozen 2,000-case T=30 bank or registered T=15 view, one million prior contrasts and the positive truth exactly once. Report paired case SEs separately from variation across training seeds. One seed cannot measure the latter. The primary evaluation is reserved for reporting.

Each job requests one H100 for up to 19 h 59 min, 159 h 52 min in aggregate. The application has no four-hour stop. Slurm enforces the allocation. Compare actual preparation, training, scoring, CPU and GPU use, peak memory and synchronized batch-one final-design and complete-episode latency separately. Throughput uses 16 episodes per batch. The [earlier eight fits](../paired/RESULTS.md) consumed 5.23 H100-hours in total plus separate development work. Timing for this revision will depend on the fresh profiles. No new EIG or timing is inferred from the previous models.
