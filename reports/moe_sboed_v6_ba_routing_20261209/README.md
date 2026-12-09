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
