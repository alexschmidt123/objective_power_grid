# Prospective expert training for the quadratic-router V6

**RETIRED_NO_RESTART · December 12, 2026.** Historical method description and results. [Retirement record](../../configs/moe_sboed/v6/retired_no_restart.json)

This location-finding configuration changes the auxiliary training loss for the learned and independently trained uniform policies. Both retain the four normalized 128-dimensional experts, shared 128→32→2 decoder, independent initialization, terminal sPCE design objective, and the same routing and deployment settings as the quadratic-router parent. The per-run schedule remains 20,000 updates of 2,000 fresh episodes with 8,000 training contrasts. Costs of the new auxiliary queries count toward the four-hour allocation.

Each auxiliary task favors its own expert at weight 0.40 and gives the three peers 0.20 each. Their normalized features go through the deployed shared decoder and the benchmark's feasible transformation. The chosen expert and shared decoder receive this task's gradient. The auxiliary calculation fixes the peer features, history encoder and prefix belief. The direct full-trajectory gradient still trains the complete design policy. Deployment uses only the learned or uniform mixture.

| Expert | Quantity optimized at the favored feasible design |
|---|---|
| Occupancy | Expected squared change in the posterior mean of the two-source occupancy vector. This estimates the reduction in Bayes squared-error risk for occupancy. |
| Discrimination | Posterior-weighted pairwise Bhattacharyya affinity between predictive observations. Lower affinity means easier discrimination. |
| Joint geometry | Expected squared change in the posterior mean of the original five source-exchangeable geometry summaries, averaged over the five coordinates. |
| Future opportunity | Current information plus the expected best follow-up information proxy after the possible observation. The follow-up menu contains the four feasible probes from the current prefix. Its coordinates are held fixed in the private gradient. The observation can change which follow-up is best. The auxiliary term vanishes at the final decision. |

For node probabilities w, an observation y induces updated probabilities proportional to w times the observation likelihood. The first, third and fourth tasks integrate over every prefix-belief node and use three-point Gauss–Hermite quadrature for observation noise. The fourth task uses posterior KL for current information. Its next-step proxy is minus the log of the posterior-weighted pairwise Gaussian affinity. This two-step finite-menu approximation has a shorter horizon than the terminal design and RL objectives. Its gradient assumes a fixed follow-up menu. Approximate posterior quality, cubature and noise quadrature all affect the private signals. The occupancy and geometry targets assume two exchangeable sources in two dimensions and a scalar Gaussian sensor model.

Auxiliary wall time is included in the ordinary update and profile. Counters record private probe decodes, predictive means, affinity pairs, observation likelihood evaluations and follow-up utility evaluations. The existing gradient cap and scheduled auxiliary prefix sample size apply to both routing policies. No extra trajectories are generated for these private tasks.

## Verification

Run from the project root using the project PyTorch environment.

```bash
python -m unittest tools.tests.test_prospective_expert_tasks
```

The tests cover the gradient path into each expert and the shared decoder, held-fixed peers, absence of future observation and latent-truth leakage in private targets, an adaptive follow-up versus fixed follow-ups, final-stage masking, query counts, matched initial parameters, and complete small optimizer updates at both horizons with sPCE and variational BA. Only sPCE is enabled for production in this configuration. The BA smoke test does not replace posterior validation.

In a controlled finite belief under the original sensor likelihood, one source straddles an occupancy boundary and the other moves within a cell. The two candidate sensor positions induce opposite rankings for occupancy and geometry. An independent 41-point noise-quadrature calculation checks that observing at either location changes the information value of measuring there again. This controlled fixture verifies the proposed mechanisms. Evidence of learned specialization and full-horizon improvement requires independent training and paired policy evaluation.
