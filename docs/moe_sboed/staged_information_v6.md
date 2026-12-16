# Independent staged information V6

**RETIRED_NO_RESTART · December 12, 2026.** Historical method description and results. [Retirement record](../../configs/moe_sboed/v6/retired_no_restart.json)

## Full-bank result from the previous checkpoint

Sapelo2 CPU array 50718808 replayed all 2,000 original T30 cases with the frozen float64 scorer and one million prior contrasts. Each case received an independent deterministic-seed routing noise tensor. The two interventions shared that tensor, latent truth and observation innovations, and regenerated the complete trajectory. The learned policy added noise of SD 0.15 to its three identifiable mean logits. The control replaced those means by zero and added identical noise, retaining the fourth zero reference. The center in logit space corresponds to equal weights. The finite-noise expectation of each gate can differ slightly from one quarter. Both interventions used the same trained actor, SHA-256 a0b45f937b70caeffd3f99c14884657a822c51f32e9b2c866bf6f8303f697c74.

| Deployment | Full-horizon sPCE estimate (nats) | Case MCSE |
|---|---:|---:|
| Learned stochastic | 9.42015 | 0.04541 |
| Stochastic uniform-centered | 9.22794 | 0.04791 |
| Original deterministic | 6.85139 | 0.04726 |
| Historical Random | 8.21819 | 0.04528 |

Learned minus noise-matched control was +0.19222 [0.12171, 0.26272]. Learned minus deterministic was +2.56876 [2.46820, 2.66932]. Learned minus Random was +1.20196 [1.08185, 1.32207]. These are paired 95% intervals over evaluation cases for one checkpoint and one exogenous routing stream per case. Much of the improvement transfers to a uniformly centered noisy gate. The additional gain from using learned means includes a possible fixed learned preference as well as history dependence. A mean-preserving shuffled-history intervention would be required to isolate history dependence alone. The original canonical deterministic score remains archived under its original rule. These scores concern the December 1 historical architecture.

## Independent revision

The design encoder follows the location DAD dense observation encoder and additive history pooling. It encodes each action–observation pair into 128 features through a 256-wide hidden layer and scales the accumulated features by the square root of the history length. The 128-wide context includes the remaining budget. A dense 128→128→64→action provisional policy acts alone during phase A. The posterior has its own 128-wide GRU and nonlinear eight-component diagonal-Gaussian density head. The commander queries geometry, discrimination, sensitivity and opportunity from the complete history summary, posterior mean and SD and provisional action.

Each expert produces a 64-dimensional history-conditioned feature and a 64-dimensional learned query-response feature. Weighted concatenation preserves all four 128-wide packets. A shared 128-wide residual fusion head refines provisional logits. Its final weights and bias start at zero, exactly preserving the provisional action at entry to phase B. Phase B fixes the provisional policy and its encoder while preparing the commander, experts and fusion. All receive direct trajectory gradients in phase C. Only router parameters use the stage-wise leave-one-out policy gradient (499 peers per production episode). The deployed learned policy always samples three logits at σ=0.15. Independently trained Uniform always uses four exact quarters.

HEC-v2 used a packed 117→128→128 history network, 30 stage-specific posterior networks and a previously trained 330,280-element SG provisional subsystem. It used trained legacy/response adapters and anchors, a bounded residual in physical action units, and an inherited opportunity critic. This revision learns the density, dense provisional policy, commander and both packet channels from fresh weights. It restores three discrimination probes, a full upper-triangular posterior-averaged Fisher summary, and three first probes × three predictive outcomes × three follow-ups. The opportunity feature uses finite likelihood reweighting and prospective predictive variance. Follow-up probe values depend on the hypothetical posterior and the follow-up locations are commanded by the observed prefix. The revision contains no critic. The location adapter supplies an analytic Jacobian and scalar Gaussian observation model. Other observation models need a compatible predictive-outcome rule and likelihood before use.

For each Gaussian component and latent dimension d, the 2d offsets are ±√d times the coordinate vectors. Each gets conditional weight 1/(2d). Their average is zero and their second moment is the identity. Multiplying by diagonal component scales and integrating across component masses reproduces both within- and between-component covariance. At t=0 location finding uses eight exact standard-normal prior cubature points. Later steps use 64 points. Nonlinear predictive values are approximations. Dense Fisher representations require O(d²) output and O(Kd·d²) accumulation with K components and 2d nodes per component. The implementation accepts alternative latent dimensions and explicit benchmark prior cubature. It has not been benchmarked at large d.

## Locked schedule

The stage file `configs/moe_sboed/v6/staged_information.yaml` was locked with SHA-256 298bc08fada8ec6ae08829d3c8dca677d2be2f25a70dbcce69ceaf728641bb47 before opening the new frozen-bank scores. The same schedule applies to both estimators and both routing variants.

| Stage | Batches | Design updates | Posterior updates | Learned router updates |
|---|---:|---:|---:|---:|
| A, fresh posterior preparation | 1,000 | 0 | 1,000 | 0 |
| A, provisional design | 5,000 | 5,000 | 5,000 | 0 |
| B, uniform expert preparation | 4,000 | 4,000 | 4,000 | 0 |
| C, joint optimization | 10,000 | 10,000 | 10,000 | 10,000 |

Each batch has 2,000 fresh episodes, giving 40 million training episodes and 19,000 design updates on completion. All arms train their own posterior. During the first 1,000 batches, half the trajectories explore the box and half use the initial provisional policy. Subsequent posterior training replays a random 20% of examples from the final preparation batch and uses fresh on-policy histories for the rest, at the same total prefix label budget. No replay examples enter the direct design objective. BA uses its own terminal log-density ratio throughout. Posterior weights are held fixed in the design backward pass while history derivatives remain live. The density fit uses detached histories. Route scoring uses detached sampled logits, returns and inputs from the same pre-update snapshot. The learned routing SD declines linearly from 0.40 to 0.15 in phase C.

A separate 128-case development stream validates the provisional and complete policies at the four boundaries. Each validation computes own-policy and common broad-action histories, joint truth log density by stage, NLL, gain versus prior, marginal 90% coverage and covariance trace. The same cases are reused for longitudinal comparisons. Four boundaries cost 1,024 simulated validation trajectories (256 per boundary, two policies per truth), charged in wall time separately from fitting. BA must have positive lower 95% case bound for terminal density gain and terminal marginal coverage in [0.80,0.99] on both sets after posterior preparation and before activating expert refinement. Failure is recorded and stops that arm. This checks an operational minimum on the development distribution. A cross-policy density assessment on a stronger policy's histories is also scientifically important.

| Per complete training run | T15 | T30 |
|---|---:|---:|
| Simulator observations and posterior prefix labels, each | 600,000,000 | 1,200,000,000 |
| sPCE training likelihoods including truth | 1,140,570,000,000 | 2,281,140,000,000 |
| BA contrast likelihoods | 0 | 0 |
| BA design/reward prefix density scores | 570,000,000 | 1,140,000,000 |
| Discrimination signal queries | 75,936,000,000 | 156,576,000,000 |
| Fisher vector Jacobians | 25,312,000,000 | 52,192,000,000 |
| Prospective signal queries | 141,120,000,000 | 302,400,000,000 |
| Prospective likelihood weights | 211,680,000,000 | 453,600,000,000 |

These counts describe logical forward evaluations. Backpropagation and checkpoint recomputation add device work. Full evaluation adds 2,000 × T × 1,000,001 likelihood terms per trained policy. Training and evaluation use distinct RNG streams. The full-bank scorer and prior draws are hash-verified. The allocator measures complete 2,000-episode updates in each phase, charges profiling time, reserves 600 seconds for evaluation and limits each revised cell to four H100-hours including profiling. It releases a pair only when both estimates fit. The physical GPU chunk can be increased above the base RNG block size or reduced on a profile OOM while preserving draws and peer groups. Full runs use the measured execution chunk. Cost pilots and validation gates do not create primary scores.

## Gradient investigation

On the previous terminal T30 uniform checkpoint, 12 fresh batches of 32 episodes and 256 contrasts screened for large direct terminal gradients. In the three largest batches, selectively blocking E4 derivatives gave norms of 46.5, 14.7 and 132.9 versus original 99,836.9, 1,047.1 and 718.1. E3 blocking gave 3,571.7, 362.4 and 24.9. Disconnecting recurrent history derivatives gave 54.3, 28.5 and 71.5. E1/skew blocking barely affected the worst batch. These interventions preserved all forward scores. On the worst batch, blocking E4's prospective mass derivatives alone left 32,386.5, and blocking its future signal derivatives alone left 1,610.6. Their effects interact across the closed loop. The dominant terminal parameter group was the provisional readout (81,133), which receives the amplified gradient through multiple later designs. The archived state at historical update 4,550 is unavailable; this experiment diagnoses the reproducible terminal failure.

The revision regularizes direction normalization using x/√(‖x‖²+0.05²), floors the denominator of standardized skew with the squared prior-unit scale, retains normalized log weights for hypothetical updates, evaluates centered predictive variances, and compresses positive future utilities with log1p. The simulator's noise and likelihood are unchanged. A gradient-norm ceiling of 100 is applied separately to design, posterior and router after accumulating the full batch. Logs keep the raw module norms and both raw and post-clipping group norms. The finite-gradient checks cover zero commander directions, nearly degenerate components, concentrated log mixture weights, Fisher derivatives and full closed-loop finite differences in both estimator modes. Whether the revision reduces late-training spikes requires the actual training traces.

## Reproduction

Use the repository root and existing environment. The array order is T15 then T30, sPCE then BA, learned then uniform. Profile and production submitters invoke `bash run.sh --config configs/moe_sboed/v6/staged_information.yaml --staged-information --moe-sboed-v6` with the horizon, estimator, method and receipt arguments selected by the Slurm script. An isolated study folder prevents collisions with archived terminal weights.

```sh
python3 -m unittest -v tools.tests.test_staged_information tools.tests.test_information_router
profile_job=$(sbatch --parsable --array=0-7%4 --time=00:08:00 scripts/slurm/staged_information.sbatch profile "$receipts")
sbatch --dependency="afterany:$profile_job" scripts/slurm/staged_decision.sbatch "$receipts" "$profile_job"
```

The cost decision records skipped cells and actual jobs. A dependency-based CPU report writes `STUDY_RESULTS.md` and `study_results.json` after the released jobs terminate. The retrospective routing diagnostic and its case-wise aggregation live in `tools/moe_sboed/v6/staged_diagnostic.py` and `staged_comparison.py`.
