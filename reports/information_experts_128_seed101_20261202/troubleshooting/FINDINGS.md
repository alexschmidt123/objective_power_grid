# Why the 128-feature V6 scored poorly

At seed 101 the common expert policy was already learning weak designs before the first router update. Learned routing partly recovered the loss. The strongest numerical finding is unusually large amplification of observation changes through the closed-loop design policy, with a substantial contribution from the Fisher-information expert. The production logs also show that the posterior used by all four experts generalized poorly to broad-design histories. The fraction of lost EIG attributable to these mechanisms is unknown.

## When learning deteriorated

These are the scheduled development checks on 128 cases, with 2,000 training-style negatives. Compare values within each horizon. The official terminal estimates elsewhere use 2,000 cases and one million negatives.

| Policy | Update 1,000 | 6,000 | 14,000, end of uniform phase | 20,000 |
|---|---:|---:|---:|---:|
| T=15 learned | 6.135 | 4.569 | 3.928 | 5.087 |
| T=15 uniform | 6.135 | 4.569 | 3.928 | 2.798 |
| T=30 learned | 4.097 | 5.112 | 4.249 | 5.804 |
| T=30 uniform | 4.097 | 5.112 | 4.249 | 5.192 |

During updates 6,001–14,000 the median logged raw design-gradient norm was 6,802 at T=15 and 12,252 at T=30. One global norm cap of 100 applies jointly to the history, commander, four expert representations and head. A large gradient in one component can rescale all of them before Adam. The optimizer also normalizes with running moments, so the clipping factor alone cannot predict parameter movement. Across the full learned-routing phase the current median raw design norm was 148,747 at T=15 and 8,473 at T=30. The previous learned V6 recorded respective joint-phase medians of 33 and 17, under a different architecture and schedule.

## What the designs did

Prefix information below comes directly from the archived 2,000-case score matrices. Position and movement summaries use the same first 128 canonical cases for each terminal policy. “Near a source” means within 0.5 design units of either true source, chosen descriptively for this audit. The truth was used only to summarize executed designs. A repeat means a successive movement of less than 0.1 design units.

| Policy | EIG by design 5 | EIG by design 10 | EIG at horizon | Near a source, current / previous | Repeats, current / previous |
|---|---:|---:|---:|---:|---:|
| T=15 learned | 2.588 | 4.076 | 5.265 | 12.9% / 40.4% | 4.5% / 5.0% |
| T=15 uniform | 0.430 | 1.137 | 2.834 | 3.3% / 36.1% | 11.6% / 5.9% |
| T=30 learned | 2.288 | 3.704 | 6.356 | 20.1% / 33.3% | 6.0% / 6.1% |
| T=30 uniform | 2.984 | 3.842 | 5.300 | 14.4% / 39.2% | 63.0% / 16.9% |

T=15 uniform always started at (2.649, −3.096). Its first design yielded 0.099 nats across the full evaluation bank. The previous uniform version started at (0.784, 1.314) and yielded 0.649. T=30 uniform initially acquired 2.984 nats by design five, ahead of its predecessor’s 2.458, then acquired only 2.317 more over 25 designs. Its predecessor acquired 8.368 over those same remaining stages. At both horizons the learned policy continued acquiring information, but sampled near either source much less frequently than its predecessor. No final action coordinate exceeded 3.8 in absolute value on the inspected cases. Repetition, poor placement, and sensitivity are distinct behaviors.

![Mean cumulative information on the original evaluation bank](prefixes.png)

## Where the sensitivity comes from

For each case, at the frozen checkpoint, differentiate the last 2D design with respect to the first *standard-normal observation innovation*, holding truth, subsequent innovations and the routing stream fixed. A large value means a steep local derivative. It cannot be extrapolated to a finite one-standard-deviation change, since designs are bounded.

| Policy | Current median | Previous median | Current 90th percentile | Previous 90th percentile |
|---|---:|---:|---:|---:|
| T=15 learned | 12.830 | 0.217 | 1,452.38 | 1.40 |
| T=15 uniform | 0.390 | 0.201 | 3.63 | 0.96 |
| T=30 learned | 0.592 | 0.073 | 20.42 | 0.31 |
| T=30 uniform | 0.125 | 0.101 | 1.77 | 0.70 |

The first, middle and last inspected transitions also permit a local chain-rule decomposition through each expert feature packet. For learned T=15 at design two, the 90th percentile of the sensitivity norm to the previous **observation** was 13.45 through E3, versus 0.59 through geometry, 0.38 through discrimination and 0.42 through sequential opportunity. At learned T=30 the corresponding values were 1.12, 0.21, 0.15 and 0.34. E3 also led at both later inspected decisions for both learned checkpoints. Norms are measured separately for each path and their quantiles do not add. The router also reads history directly. These measures locate a source of amplification at the terminal checkpoints. They do not reconstruct component-wise training-loss gradients from prior updates.

The Fisher query differentiates the sharp location likelihood with respect to each latent, squares those derivatives in a posterior-weighted Fisher matrix, and lets design optimization differentiate that response again through probe position and belief. That exposes second derivatives of the likelihood mean in a sequential feedback loop. The final LayerNorm controls feature scale. It places no comparable bound on the derivative through that loop. This explains how correct local derivative tests and very large training gradients can coexist. E3 dominates the inspected learned-policy transitions, but T=15 uniform also performs badly with much milder terminal amplification. The findings support more than one failure mechanism.

## What the experts could see

At update 14,000 the approximate posterior's mean terminal log-density gain over the prior on broad uniform-box validation designs was −2.84 nats at T=15 and −7.03 at T=30. On the corresponding on-policy histories it was +1.51 and +1.88. T=30 broad-design marginal 90% coverage was 68.2%. These are density and coverage measures. They are different from sPCE EIG. They establish a distribution-dependent posterior weakness but cannot determine how much information a better posterior would have recovered.

There is also a coordinate-range mismatch worth resolving. The E2 and E3 probes and the E4 first probes are bounded commander outputs in [−1,1] fed into the original physical feasibility map 4 tanh(z/2). Their maximum coordinate magnitude is therefore 1.8485. The actual design head can use the full (−4,4) range. The learned T=30 policy's mean first design was (−2.84, 3.26), outside those experts' candidate box. E4 follow-ups can reach approximately ±3.046 because they include a second bounded shift. V4 instead formed physical probes relative to a posterior-derived anchor. The 128-feature implementation also passes head logits directly to feasibility, while the independent feature reference multiplies them by two to reproduce V4's 4 tanh(z) head scale. That head convention changes the slope for the same logits, although a learned head can compensate. Neither discrepancy proves the size of its contribution to EIG.

## Repair priority

First address the Fisher feature's conditioning in the shared expert policy. Preserve posterior-weighted matrix, correlation and directional information, with full differentiability. Assess the repair on the recorded high-sensitivity histories using the derivative of the executed design, since small algebraic derivative residuals or a bounded feature norm alone did not catch this issue. Explicitly reconcile the internal probes' physical range with the designs they are intended to assess. The broad-design posterior weakness is a separate issue to resolve under the same independent budget. The evidence gives little reason to change the routing-credit estimator first. Testing a repaired method's EIG would require separately authorized training. The current artifacts and endpoints remain the record for this run.

## Verification

The CPU inspection used the terminal checkpoint hashes from the original receipts, the original canonical bank, the first 128 consecutive cases, batch size 16 and the original case-indexed deployment innovations. Across four current checkpoints, the largest absolute discrepancy in a replayed gate was below 2.4 × 10⁻¹⁰. Across gates and response RMS entries the maximum discrepancy divided by one plus the absolute archived value was below 5.4 × 10⁻⁹. Previous-version replay matched its saved physical designs to within 1.5 × 10⁻¹³. The 2,000-case prefix data came from the existing score matrices, without recomputing any contrast scores. Only the terminal weights were retained for the current runs. Earlier checkpoints' actions and per-module gradients are unavailable. This is a factual trace of seed 101 on the development bank, with no retraining or policy interventions.

The directory includes the raw trace summaries, trace code and figure generation code. Sources inspected include the current policy and trainer, the previous channel policy, the independent feature reference, V4 specialist queries, and the benchmark feasibility transform.
