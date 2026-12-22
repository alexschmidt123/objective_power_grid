# Why the new expert gate trails uniform

Location finding, T=30, 16,000 training contrasts, seed 101. The [primary comparison](RESULTS.md) used the frozen 2,000 shared cases and one million prior contrasts with one positive truth. All scores estimate EIG by sPCE in nats. Uncertainties are case SEs conditional on the fitted policies and bank, paired for differences. We have one training seed.

**The adaptive gate improves the actions of the network that learned to use it. The complete trained policy still collected less information than the independently trained uniform policy, especially at decisions 7–9.** Changing those decisions to a fixed schedule at inference made the terminal deficit larger. The training cause remains open.

## Where the gap appears

| Decisions | Adaptive gain | Uniform gain | Adaptive minus uniform | Adaptive minus previous full Soft MoE |
|---|---|---|---|---|
| 1–5 | 3.3841 | 3.2213 | +0.1628 ± 0.0297 | −0.0708 ± 0.0269 |
| 6–10 | 2.7190 | 3.1009 | −0.3819 ± 0.0431 | −0.1264 ± 0.0339 |
| 11–30 | 6.5799 | 6.5007 | +0.0792 ± 0.0467 | +0.0782 ± 0.0404 |
| Full horizon | 12.6830 | 12.8229 | −0.1399 ± 0.0357 | −0.1191 ± 0.0331 |

Each row subtracts the cumulative score just before the interval from the score at its end. The exploratory 7–9 interval alone contributes −0.5196 ± 0.0367 relative to uniform. Step 10 recovers 0.1377 ± 0.0211. The paths already differ by then. This timing alone cannot identify which component is responsible.

## What the gate learned

- All four training runs started at 0.25 per expert with identical initial batch scores of 2.734696. The adaptive and stage-only logits were exactly zero. Four separate expert initializations, no prior checkpoint, no RL and no fine-tuning. Training used 20,000 joint pathwise updates for the learned gates.
- On the primary bank, mean adaptive weights were 18.46%, 24.73%, 23.14% and 33.67%. The largest weight across 60,000 decisions was 84.47%. No single-expert collapse occurred.
- Relative to a flat 0.25, 17.9% of squared weight deviation came from global expert preferences, 61.0% from changes in average weights across steps, and 21.1% from differences across cases at the same step. The previous full model had a similar 20.9% case share. The new within-step SD was three times larger (0.0524 vs 0.0174). More movement did not translate into a higher score.
- Adaptive beat the separately trained stage-only gate by 0.1136 ± 0.0354. Stage-only itself lost 0.2535 nats to uniform despite its largest weight reaching only 27.08%. The point estimates add up to the −0.1399 deficit, but these are separate fits with different capacities. This comparison cannot isolate the causal effect of a particular set of weights.
- In the frozen adaptive model, replacing routing by the average per decision from 512 independent cases cost 0.5902 ± 0.0353. Shuffling across cases cost 1.2991 ± 0.0430. Forcing all weights to 0.25 cost 3.1400 ± 0.0612. The [full control table](RESULTS.md) includes all four inherited single-expert paths. These are interventions in a trained network. The separately trained uniform model learned its encoder, experts and decoder under equal mixing from the first update.

## Independent replay on Sapelo2

Both CPU checks used the same 768 fresh cases, shared noise and one million fresh prior contrasts, seed 898310. They are supplementary checks. The locked primary data were excluded. The accelerated terminal scorer was checked against the original likelihood on two cases per replay to absolute tolerance 1e−9. The prefix check compared the two original cases at every tested step. No model updates or checkpoint selection occurred.

| Replace adaptive weights by the calibrated step averages | Terminal change relative to unchanged adaptive |
|---|---|
| Only decisions 1–5 | −0.1595 ± 0.0385 |
| Only decisions 6–10 | −0.4164 ± 0.0476 |
| Only decisions 11–30 | −0.4556 ± 0.0452 |
| Every decision | −0.6951 ± 0.0546 |

The [window test](probe_51276245.json) reran subsequent observations and actions. Windows interact, so their losses cannot be summed. On this fresh bank the intact adaptive policy trailed intact uniform by 0.1305 ± 0.0550. Switching entire policies at decision 11 also hurt. Uniform followed by adaptive lost 0.3805 ± 0.0597 relative to intact adaptive, and adaptive followed by uniform lost 1.3794 ± 0.0806. Each continuation encountered another policy’s histories. These stress tests show why simply swapping in a better early policy is unreliable.

### What changed in the actual measurements

During decisions 7–9 the adaptive policy spread its measurements between the two sources more often. The nearest source was the same for all three measurements in 71.6% of cases versus 82.8% under uniform and 82.2% under the previous full model. Mean distance to the nearest true source was 0.554, versus 0.429 for uniform (difference +0.125 ± 0.009) and 0.459 for the previous model. By step 10 adaptive and uniform distances were 0.296 and 0.307.

For these same three decisions, the mean norm of the gradient of the noiseless observation with respect to the four source coordinates was 5.56 under adaptive, 10.39 under uniform and 8.06 under previous full routing. The adaptive minus uniform difference was −4.82 ± 0.32. This measures local sensitivity to source location. It does not measure posterior information by itself. In this simulator a close measurement can distinguish nearby positions, while repeatedly observing the same direction may be redundant. Together these observations suggest that adaptive delayed precise local measurements while covering both sources. The true sources were used only for retrospective diagnostics. These comparisons do not prove that changing the distance alone would improve EIG.

### Does the gate itself hurt on an identical history?

For each decision the [single-decision replay](prefix_51276336.json) starts from the intact adaptive history, changes only that decision’s weights, and uses the same truth, noise and contrasts. Positive values favor the intact gate. Each row starts over from the intact path. The rows cannot be added to obtain terminal effects.

| Decision | Immediate gain from adaptive weights over step averages | Mean sensor displacement |
|---|---|---|
| 6 | +0.0327 ± 0.0105 | 0.282 |
| 7 | +0.1110 ± 0.0218 | 0.323 |
| 8 | +0.0482 ± 0.0240 | 0.282 |
| 9 | −0.0115 ± 0.0276 | 0.289 |
| 10 | +0.2580 ± 0.0286 | 0.273 |

At decision 9, where the gap to independently trained uniform grew fastest, the direct effect of adaptation was unresolved. The step-10 recovery depended strongly on adapting the weights. Early routing being too aggressive during training remains an untested hypothesis.

## Training interpretation and next test

The [new architecture](PROTOCOL.md) gives every expert the same history summary, removes learned input dispatch, and makes each response both a feature sent to the decoder and a key used to determine its own weight. The previous full model computed weights from history before seeing the responses. In the new gate an expert can change the output by changing its feature or its weight. The router can therefore become essential to the trained decoder without making the complete policy better than uniform. The separate stage-only fit shows that even near-equal weights can coincide with a different, weaker policy. Both architectures changed more than one factor, and this one seed cannot establish a unique training cause.

With 16,000 training contrasts, sPCE cannot exceed ln(16,001) = 9.6804. Across the last 40 logged batches, adaptive averaged 9.6093 and uniform 9.6139. The true draw held over 99% of the normalized likelihood mass for 84.7% and 85.4% of cases respectively. This leaves little training signal on many episodes. It applies to both fits and cannot by itself explain which one wins. The primary evaluation uses one million contrasts.

The next discriminating test would retain identical forward routing and block just the gradient from the attention keys into the expert responses, preserving the direct feature gradient and the learned query. Compare this with the current gate and independently trained uniform from scratch under multiple matched seeds. Use independent development cases for any design decisions. This tests whether coupling feature learning to gate learning contributes to the deficit. No new training was launched.

## Reproduction and compute

- [Primary protocol, bank and scorer hashes, checkpoint hashes and paired estimates](summary.json) and [training, GPU and inference costs](RESULTS.md). The two fresh fits used 1.77 H100-hours together. Previous full and uniform fits were reused. Historical model development and testing costs are linked in the primary report.
- Sapelo2 CPU node d2-9, 12 cores per job. [Window replay](probe.py) job 51276245 used 208 s allocated, 206.41 s Python time, 895% CPU and 2,062,400 KiB peak RSS. [Single decisions](prefix.py) job 51276336 used 106 s allocated, 105.62 s Python time, 1,096% CPU and 1,100,012 KiB peak RSS. The total allocation was 1.047 core-hours. No GPU was requested. Times include replay and scoring. CPU model and local reporting time were not measured.
- Run [diagnose.py](diagnose.py) with `--primary` where the original runs or local diagnostic copies exist and `--fresh` beside the untracked case archive `probe_51276245.npz`. The [window](probe.sbatch) and [prefix](prefix.sbatch) scripts reproduce the checks on the cluster with the original checkpoint paths. Replays use the same seed and write job-specific outputs.
