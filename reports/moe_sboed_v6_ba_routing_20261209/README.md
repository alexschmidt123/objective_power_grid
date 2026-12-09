# T=30 BA routing audit, seed 101

The completed critic-guided V6 scored 12.2294 ± 0.0428 nats. The independently trained uniform control scored 12.4323 ± 0.0411. The paired difference on the 2,000 frozen cases was −0.2029 ± 0.0531 nats (case MCSE). Both runs completed 10,001 design updates and failed all three scheduled posterior checks in report-only mode. These are development results on a previously used bank.

Keeping the learned checkpoint fixed and changing only its deployment weights to 0.25 gave 12.2270 ± 0.0429. The paired change from restoring learned routing was +0.0024 ± 0.0125. Under fixed weights at deployment the two trained checkpoints differed by −0.2053 ± 0.0531. The experiment does not identify which training update caused this difference.

The CPU scoring check uses a separate NumPy likelihood reduction on cases 0, 999 and 1999 for each actor, with the truth included once among 1,000,001 likelihoods. With identical actions and observations the two scorers agreed within 9e-15 nats. Regenerating complete paths on CPU reproduced the original GPU scores within 1.84e-5 nats on those cases.

Run the independent check from the repository root in the native BA environment, with paths to the two completed run directories and the canonical NPZ.

```sh
python3 -m tools.moe_sboed.v6.check_native_ba_scores \
  --learned "$LEARNED_RUN" --uniform "$UNIFORM_RUN" --bank "$FROZEN_BANK"
```

The text files give checkpoint hashes, per-case spot checks, matched case comparisons and held-out ranking uncertainty. The archived deployment and ranking scripts use Sapelo2 campaign paths. Large arrays and trained checkpoints remain in experiment storage.

## Mechanism checks

In the archived BA actor, the first decoder layer computes a bias plus the sum of four terms, each equal to the gate weight times a private learned linear projection of the expert features. Equal weights therefore leave substantial freedom for the decoder and experts to set their own relative magnitudes. The fixed-uniform control is a trained adaptive policy. On 512 fresh cases (seed 91744749), at steps 16–20, the median ratio of largest to smallest projected feature norm was 2.99 in the learned checkpoint and 4.59 in the independent uniform checkpoint. This measures hidden-vector magnitude. It does not measure expert utility or causal contribution to EIG.

The opt-in `--normalized-expert-fusion` applies nonaffine LayerNorm to each 128-dimensional projected vector before multiplying it by its gate weight. The original projection blocks, shared bias, nonlinear decoder and feasible action transform are retained. The production actor, the router's four design probes, adaptive suffix replay and critic correction use the same fusion. This controls magnitude; the decoder can still favor directions more relevant to a design.

A separate check found that the archived posterior returns the log of the Gaussian-mixture density plus a constant density floor of 1e-27 (with the addition inside the logarithm). This function does not integrate to one on the benchmark's unbounded latent space. The constant dominated on 8 of 512 broad-design histories for learned V6 and 9 of 512 for uniform. It dominated on zero of 512 on-policy histories for each. The opt-in `--normalized-ba-density` uses the normalized Gaussian mixture in log space for posterior fitting, design rewards, replay credit and validation. Historical configurations retain the archived behavior. Broad-design validation undercoverage can have additional causes.

Both switches are independently available to the native BA runner, or as trailing Slurm arguments after the existing campaign mode. Give learned and independently uniform-trained cells identical settings. The current undiscounted pair predates these changes. No production result exists for either correction.

The replay estimator was tested against the gradient of an adaptive two-stage Gaussian experiment with an analytic posterior and common Monte Carlo draws. The stage-one replay estimate was 0.20100 versus 0.20179 for the reference derivative (paired MCSE 0.00889). The corresponding stage-two values were 0.14339 and 0.14485 (0.00443). Short runs through the archived and revised training paths also reproduced the actually executed noisy designs, recovered the terminal BA reward from the recorded increments, and moved the router parameters in the direction specified by their score objective.
