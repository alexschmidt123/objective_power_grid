# Independent information-aware V6

Four fresh experts collaborate on one experimental design. All inputs are measured history, remaining budget, a fresh density estimate, or queries of the known model.

```text
observed designs and observations
    ├─ history GRU ────────────────┐
    └─ posterior GRU + Gaussian mixture ─┤
                                     ▼
                     provisional design and commander
                                     │
      geometry    discrimination    sensitivity    sequential opportunity
          └───────────┴─────────────────┴────────────────┘
                    four separate feature slots
                                     │
             three Gaussian logits + zero reference, or quarters
                                     │
                   concatenate four weighted slots
                                     ▼
     shared head + provisional logits → benchmark feasibility → next design
```

The geometry expert measures moments along a commanded direction in the complete latent space. The discrimination expert exponentially tilts two sets of posterior-node weights and estimates their expected predictive Gaussian KL. The sensitivity expert measures the mean standardized directional derivative and the directional Fisher information at a commanded design. The opportunity expert reweights nodes at two hypothetical predictive outcomes, then compares predictive variances at two feasible successor designs. Its opportunity response vanishes at the last decision. The location adapter uses the original log-signal likelihood and analytic directional derivative with autograd through mixed derivatives. The model-query interfaces admit other dimensions. History-dependent physics and non-Gaussian noise would require an appropriate adapter and validated query operators. Only static additive Gaussian observations are implemented here.

The four-component diagonal Gaussian mixture has its own recurrent encoder. Every episode starts from quadrature nodes drawn from the actual prior. Subsequent integration uses four fixed antithetic standardized nodes per component. The nodes and two prospective observation scenarios approximate integrals; the implemented functions are differentiable. The finite quadrature does not guarantee an accurate belief, Fisher expectation or future-value estimate. The posterior density itself uses all Gaussian components with an exact log-sum-exp. Prefix NLL fits all nonempty prefixes on detached on-policy tokens, with no external teacher.

For sPCE, one generating truth and the same 2,000 prior negatives score all prefixes in log space. For BA, each prefix uses log q(truth | history) minus log prior(truth). In either mode G0=0 and reward increments telescope to the same terminal objective. Conditional on each frozen trajectory-generating snapshot, the design group maximizes terminal G by backpropagation through all observations, posterior outputs, commander, reparameterized gates and future actions. Posterior and router weights are frozen during that derivative. The posterior group fits prefix NLL on detached histories. The router group recomputes the three-logit normal log density with fixed sampled logits and detached states. The return G_T−G_t uses a stage-wise leave-one-out baseline over the original independent peer blocks of 500 episodes. All three gradients are accumulated before any optimizer mutates parameters. This is a conventional score-function gradient applied to continuous expert coordination. Gate noise standard deviation declines linearly from 0.4 to 0.15 across 20,000 updates. Deployment always uses softmax of the three mean logits plus a zero reference. The stochastic training objective can differ from deterministic deployment performance.

Credit for slot j equals the scalar product of its feature with the downstream terminal derivative of its weighted slot, minus the gate-weighted average of the four such products. Tests perturb gate mass at the first decision and regenerate the entire suffix under matched truth, contrast particles, observation noise and router noise. Credit is diagnostic. No auxiliary diversity objective is used. In the evaluation diagnostics, response and query quantiles and the norms of contributions after the first fusion linear transformation use common exogenous histories. Terminal credits use closed-loop on-policy trajectories. Expert interventions can change all subsequent observations.

An audited HEC-v2 candidate scored 12.92935 and its inference-only uniform intervention 12.93794 nats. The best standalone frozen pathway was E4 at 12.42782. The full policy minus E4 was +0.50153 [0.42638,0.57668]. An archived specialization audit measured local downstream action Jacobian norms of 0.0755, 0.1803, 0.0603 and 0.4253. The older probe omitted learned response coordinates for E1/E3. The separate 2,048-case router-only trial gave −0.03349 [−0.11369,0.04671] against ordinary continuation. A subsequent counterfactual V3 router scored 12.80936 on the canonical bank against 12.80310 for original V3, paired difference +0.00626 [−0.00227,0.01479].

The historical audit used hec_policy.py, v2_policy.py, query_response.py, v2_tasks.py, prepare_v2.py and train_v2.py under the preserved moe_hec_v2_icml_20261109/source archive. The new code uses no frozen SG or opportunity critic. All four expert weights, both encoders, commander, provisional policy, router and head are initialized independently of earlier methods. Paired runs match nonrouter initial values and the prior, observation-noise and exploration streams.

Source modules are src/research/moe_sboed/v6/information_router.py, information_training.py, tools/moe_sboed/v6/independent_information.py and information_report.py. Run settings are configs/moe_sboed/v6/independent_information_{spce,variational_ba}_T{15,30}.yaml and the SHA-locked expert_history_matched20k_seed101 training configuration. Production always requests 20,000 direct updates with 2,000 fresh episodes each. Profiling uses separate outputs and seeds restart from scratch for every production run. The peak per-run allowance is four H100 hours including charged feasibility work, with ten minutes reserved for terminal evaluation and diagnostics. Timing uses explicit CUDA synchronization around optimizer steps and evaluation.

### Objective and parameter updates

Write P_t(l) for the sum of stage log likelihoods on the positive trajectory under particle l. Then G_t = P_t(0) − logsumexp_l(P_t(l)) + log(L+1) in sPCE mode, and G_t = log q_ω(θ₀ | h_t) − log p(θ₀) in BA mode. In the latter case the gap from mutual information is the expected KL from the true posterior to q_ω, for a policy evaluated under its own trajectory law. G₀ is zero in both modes. The increments are r_(t+1) = G_(t+1) − G_t, and the undiscounted return from the routing decision is R_t = G_T − G_t. Only the selected estimator is used as a design objective and routing reward.

For soft routing, v = μ_φ(s) + σ ε with three standard normal coordinates. The four weights are softmax([v,0]). The design loss is −mean(G_T). The posterior loss is the mean negative log density of the simulated truth at each nonempty observed prefix. The router loss is −mean_episodes Σ_t stopgrad(R_t − b_t) log Normal(stopgrad(v_t); μ_φ(stopgrad(s_t)), σ²I), where b_t averages the other 499 returns at stage t within a peer block. Sampling truth or routing noise in a different episode is independent. All optimizer steps use the same pre-update trajectory snapshot. Mean-logit deployment needs no routing random numbers.

Each HEC-v2 frozen contribution study used its own scope. On one 256-case commander diagnostic the full-minus-zero-command effect was +0.317 [0.107,0.527], while full minus stage-conditioned commands was −0.085 [−0.195,0.026]. Item-specific competency probes do not establish that learned routing improves full-horizon EIG. The new study uses exact full-suffix finite differences on test problems. It allocates no separate production removal/replacement or stochastic-deployment sweep.

Tests: python -m unittest tools.tests.test_information_router. On an allocated Sapelo2 H100 use bash run.sh --independent-information --moe-sboed-v6 --config CONFIG --method METHOD --experiments EXPERIMENTS --bank-dir BANK --receipt NEW_RECEIPT. The Slurm launcher scripts/slurm/independent_information.sbatch uses this command. The CPU cost planner with --record-only records completion projections and pair decisions. A CPU eligibility array releases each corresponding production task through aftercorr. The CPU report has an afterany dependency on production.
