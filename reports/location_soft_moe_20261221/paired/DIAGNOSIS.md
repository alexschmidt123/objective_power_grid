# Why the mean-pooled Soft MoE lost EIG

Location finding • seed 101 • 21 December 2026

**The largest regression is already present with the router removed.** The strongest architectural suspect is the early compression of history. The results also show an additional disadvantage from joint training with adaptive routing. The learned policy still relies on its router at inference.

## Separate the two effects

The [previous 8k models](../../location_five_seed_20261217/RESULTS.md) and the [mean-pooled models](RESULTS.md) use the same primary terminal sPCE evaluation, with 2,000 cases, one million prior contrasts, and the truth once in the denominator. T=15 uses the registered view. The uniform rows are separate training runs. All values are nats.

| Horizon | Earlier full → pooled full | Earlier uniform → pooled uniform | Drop shared with uniform | Additional drop in full minus uniform |
|---|---|---|---|---|
| 15 | 10.5919 → 8.9077 | 10.3712 → 9.0717 | 1.2995 (77%) | 0.3847 |
| 30 | 12.5518 → 11.5773 | 12.5942 → 11.8886 | 0.7056 (72%) | 0.2690 |

The arithmetic uses the change in the independently trained uniform arm plus the change in the full-minus-uniform gap. These percentages describe the observed declines. They cannot isolate causality. Input scaling, stage encoding, initialization, auxiliary training and routing also differed between generations. The earlier full model already trailed its uniform counterpart by 0.0424 at T=30. These figures condition on one training seed.

## Where the policy loses information

The earlier encoder processed the stage and the full ordered set of measurements jointly. The pooled policy embeds each design and observation separately and adds the same stage vector to every token. In the uniform arm, every expert therefore sees exactly the same mean embedding plus stage. Every pair contributes with coefficient 1/t after t measurements. In the learned arm each expert sees a slightly different weighted average. The final decision averages combine weights over all past measurements. These averages can dilute the effect of an unusually informative observation. Order invariance alone is not a defect for conditionally independent measurements.

| T=30 training contrasts | Full minus uniform through step 15 | Difference in gain over steps 16–30 | Terminal difference |
|---|---|---|---|
| 8k | +0.0456 ± 0.0445 | −0.3569 ± 0.0492 | −0.3113 ± 0.0426 |
| 16k | +0.3977 ± 0.0469 | −0.6001 ± 0.0544 | −0.2024 ± 0.0460 |

Errors are paired case SEs using the same T=30 trajectories. These midpoint scores are separate from the T=15 fits. The late loss could reflect both the earlier designs and the later policy. Raising training contrasts from 8k to 16k improved the full T=30 score by 0.1591 ± 0.0454, leaving a large gap. In the last 40 logged updates the true particle already carried over 99% of training weight on about 73% and 64% of full T=30 episodes respectively. That can weaken training gradients. It does not explain why uniform scored higher despite even more saturation.

## Why routing matters even though uniform wins

At T=30 and 16k, the four mean weights were 0.256, 0.275, 0.236 and 0.232. The largest weight over all 60,000 decisions was 0.334. Across cases at a fixed stage the average standard deviation was 0.007. The router rarely distinguished histories strongly. It never selected just one expert.

Forcing equal weights in the trained full checkpoint cost 0.2647 ± 0.0305 nats. Shuffling routing across cases cost 0.1349 ± 0.0260. Both are paired case SEs on the primary bank. These interventions measure reliance on learned routing. The separately trained uniform policy instead gained 0.2024 ± 0.0460 because its encoder, experts and decoder were optimized together under fixed weights. Turning off a trained router cannot reproduce that training process.

### Frozen dispatch and combination checks

[CPU probe 51237687](cpu_probe_51237687.json) used 192 fresh cases and one million new prior draws. The table gives intervention minus unchanged full policy, with paired case SEs. It is supplementary. The two right columns give mean pairwise cosine similarity at the final decision.

| T | Training contrasts | Equal input dispatch | Equal output combination | Expert inputs | Expert outputs |
|---|---|---|---|---|---|
| 15 | 8k | −0.571 ± 0.118 | +0.012 ± 0.077 | 0.9989 | 0.0268 |
| 15 | 16k | −0.489 ± 0.117 | −0.284 ± 0.095 | 0.9985 | 0.0173 |
| 30 | 8k | −0.247 ± 0.093 | −0.188 ± 0.100 | 0.9984 | 0.0597 |
| 30 | 16k | −0.355 ± 0.093 | −0.097 ± 0.066 | 0.9976 | 0.0762 |

Input summaries were nearly parallel. The four expert outputs were distinct, and the small dispatch differences still mattered. Evidence for the extra value of adaptive output combination is mixed. Cosine similarity includes the common stage vector and cannot establish that the inputs hold identical information.

The probe verified checkpoint hashes and checked the accelerated CPU score against the frozen scorer within 1e−9 on two cases per arm. The process used 145.11 seconds, 1,058% CPU and 649,280 KiB peak RSS on 12 allocated cores. No policy was updated. See [primary compute, latency, controls and uncertainty](RESULTS.md), [checkpoint and protocol hashes](summary.json), [previous uniform audit](../../location_uniform_diagnosis_20261221/checkpoint_audit.csv) and [the revised experiment](../history/SUBMISSION.md). The revised experiment tests a package of changes. Isolating the encoder alone would require an additional controlled comparison.
