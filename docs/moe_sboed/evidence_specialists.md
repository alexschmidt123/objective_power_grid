# V6 candidate with accumulated evidence and specialized initial queries

Apply `candidate.patch` to the frozen source of the completed probe-coordinates and balanced-stages campaign. The four replacement or added source files are also in `source-overlay.tgz` with hashes in `source.sha256`. This is a separate implementation candidate. Performance numbers for earlier V6 revisions belong to those earlier checkpoints.

## Posterior learning

For static, conditionally independent observations, Bayesian evidence combines by adding the log likelihood of each completed design–observation pair. The location adapter opts into a permutation-invariant approximation. The posterior encoder learns a feature map of each pair and supplies the mixture head with the sum of its features divided by the square root of the prefix length, plus the log of one plus that length. The explicit count makes the raw sum recoverable. The learned features approximate evidence and need not be sufficient statistics. Chronological adapters retain the recurrent posterior encoder by default.

The supervised posterior loss weights prefix t by 2t/[T(T+1)]. Each term remains a proper conditional log score on detached truth–history pairs. The weights allocate more of a finite model's capacity to later prefixes. At T=30 the last fifteen receive 74.2 percent of the loss. This choice may trade early accuracy for late accuracy. The eight-component diagonal Gaussian mixture, empty-history prior, and posterior cubature follow the previous implementation.

## Initial expert queries

- The geometry expert takes one regularized covariance multiplication of its learned full-latent query direction. This initially emphasizes directions with greater joint posterior uncertainty without selecting an eigenvector at a repeated eigenvalue.
- The discrimination expert probes the posterior centroid and two flanking sites. It evaluates predictive separation and two opposing full-latent hypothesis tilts. The physical centroid is a location-benchmark adapter that averages coordinates over the interchangeable sources.
- The sensitivity expert starts at an offset from that centroid and computes the full posterior-weighted Fisher response in the location task. Initial directions have support across the latent vector.
- The opportunity expert starts with two transverse candidate probes and two flanking follow-ups. Each prospective observation can move its follow-up according to the displacement of the updated belief's centroid. The exact likelihood still determines each hypothetical discrete belief update. Follow-up utility remains an approximation. The opportunity response is zero on the final decision.

All candidate locations only enter expert queries. Each private feature projection, the action head and all other trainable components start fresh. Zero-initialized command weights start from the stated query patterns and can depart from them during training. Both variants share corresponding initial values, soft fusion, four 128-dimensional normalized feature vectors, and the nonlinear design head.

## Terminal design objective

With one true particle and L independent prior negatives, let rᵢ be the sum over the trajectory of the log likelihood of negative i minus the true-particle log likelihood. The training score is log(L+1) minus logaddexp(0, logsumexp(r)). This is the existing trajectory-level sPCE objective in relative-likelihood coordinates. The implementation computes the contrast reduction once at the terminal step. This avoids numerical cancellation in a very small positive-particle derivative and preserves full trajectory differentiation. The finite-contrast cap remains log(2001) at the production settings. This change does not restore a strong gradient when the exact objective is already saturated. The existing saturation log measures how often that occurs.

The likelihood-based router replay, BA validation gate, routing SD at deployment, optimizer schedules, and frozen scorer come from the preceding version. Prefix reweighting applies to posterior density learning in both variants and both estimator paths. No new training episodes, expert model queries or auxiliary optimizer are introduced by these changes. Wall time and GPU memory for the new implementation require measurement.

## Verification

```sh
git apply --check ../candidate.patch
git apply ../candidate.patch
python3 -m unittest -v tools.tests.test_information_experts tools.tests.test_channel_coordination.TestCoordination.test_exact_two_stage_posterior_experiment
```

The checks cover batch versus online accumulation, static-history permutation invariance, gradient flow from the last prefix to every token, detached posterior training, initialized specialist probes, covariance direction, full-trajectory sPCE values and gradients versus the preceding formula, a derivative at a 55-nat log-likelihood gap, identical initialization across routing variants, cubature, adaptive replay, and both training paths. Publication-level claims about learned specialization, posterior accuracy or EIG require empirical evidence beyond these tests.
