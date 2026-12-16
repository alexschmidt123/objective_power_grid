# Routing attribution on the withdrawn prospective-task V6

The four frozen checkpoints are the completed seed 101 and 102 learned and independently trained uniform T=30 runs. This CPU diagnostic generated 256 new location-finding cases, paired simulator and router innovations, and one million new prior contrasts. It regenerated all 30 adaptive designs in float64. These are supplementary scores. No parameter was updated.

| Seed | Learned policy | Its own experts with fixed uniform | Its own experts with zero-mean noisy routing | Independently trained uniform | Learned minus fixed, paired case MCSE |
|---:|---:|---:|---:|---:|---:|
| 101 | 12.1690 | 12.2921 | 12.2028 | 12.4861 | −0.1230 ± 0.0686 |
| 102 | 12.1352 | 12.2644 | 12.1575 | 12.2257 | −0.1292 ± 0.0607 |

In both checkpoints the median step-to-step total variation of the actual four weights was 0.0701. Removing the sampled innovation while evaluating the preference on the same factual history gave median step-to-step total variations of 0.0018 and 0.0034. Total variation is half the sum of absolute differences in weights. The learned preference therefore changes with the observations, and the stochastic draw accounts for much of the visible variation. These two seeds do not establish global uniform optimality.

## Training-only candidate

The separate predictive_innovation configuration pairs replayed suffixes by their residual around each route’s pre-observation predictive mean. The alternative observation equals the factual observation plus the alternative predictive mean minus the factual predictive mean. Both centers use the independent approximate posterior for that branch and its actual design. Each history-dependent translation is invertible with unit Jacobian. Consequently the likelihoods in the signed posterior-branch estimator remain densities on a common sequence of predictive residuals. For sPCE the estimator subtracts the latent-specific prefix surprise, which is fixed before sampling the sign, leaving signed posterior negative entropy. The BA path uses its existing variational posterior gain. Replay counts its additional predictive-mean queries. Deployment and the uniform architecture are unchanged.

On 768 fresh episode/stage samples per checkpoint, the empirical sum of the three component variances of epsilon times credit was as follows, omitting the common horizon and exploration-scale factor.

| Seed | Raw observations, KL | Raw observations, entropy | Centered observations, KL | Centered observations, entropy |
|---:|---:|---:|---:|---:|
| 101 | 7.17 | 0.0114 | 14.62 | 0.0072 |
| 102 | 5.88 | 0.0168 | 16.72 | 0.0298 |

The entropy baseline accounted for most of the variance reduction. Centering alone increased variance on both checkpoints. Its incremental benefit with the entropy baseline was inconsistent. This measures noise in the Gaussian-mean credit, not variance of the complete parameter gradient, converged policy quality, or higher benchmark EIG. No new production configuration was trained.

Scripts expect the four archived checkpoints and configs in sibling directories 101-2, 101-3, 102-2, 102-3. Run them with the main project on PYTHONPATH. The .npy files preserve individual scores and estimator samples. The production goal of exceeding 13 nats and the separate architecture claim require full evaluations against external methods and an independently trained, history-aware dense policy with comparable training resources.
