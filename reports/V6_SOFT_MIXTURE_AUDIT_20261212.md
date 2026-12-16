# Soft-mixture routing diagnostic on fresh location-finding histories

Five trained seeds per horizon, 24 independently simulated histories per checkpoint. The intervention was the eighth decision for T=15 and the sixteenth for T=30. At the selected decision, one expert received 0.40 and each other expert 0.20. All subsequent designs were regenerated with the checkpoint’s stochastic router (SD 0.15).

| Paired terminal sPCE difference, nats | T=15 | T=30 |
|---|---:|---:|
| History-specific choice minus stage-only choice | +0.0042 [-0.0550, +0.0633] | +0.0152 [-0.0226, +0.0530] |
| History-specific choice minus current router favorite | +0.0202 [-0.0086, +0.0491] | +0.0302 [-0.0134, +0.0739] |
| Current router favorite minus average of four probes | -0.0011 [-0.0175, +0.0153] | -0.0203 [-0.0454, +0.0048] |
| E2 minus E3 where discovery favored E2 | +0.0054 [-0.0611, +0.0719] | +0.0302 [-0.0203, +0.0806] |
| E2 minus E3 where discovery favored E3 | +0.0524 [-0.0192, +0.1241] | +0.0131 [-0.0122, +0.0384] |

Each value is a mean across five checkpoint seeds with a descriptive 95% Student-t interval over seed means (4 degrees of freedom). A common fresh one-million-contrast bank is fixed within each horizon. The intervals condition on this bank. Data-dependent selections use one eight-continuation half to rank routes and the other independent half to score them, averaged in both directions. The stage-only choice is the best average route on the discovery half of the other 23 histories in that checkpoint. The history-specific choice uses simulated continuations of the particular prefix. It is a diagnostic with access to future simulations. The router favorite is the expert with the largest mean logit before noise. All three choices are scored using the same fixed-strength probes. E2 is predictive discrimination and E3 is joint posterior geometry. The last two rows test their ranking between groups. An informative reversal would give a positive held-out E2-minus-E3 difference in the first group and a negative difference in the second. This estimate may miss an underlying reversal if eight continuations rank the probes imprecisely. Intervals are marginal and exploratory.

| Horizon | Seed | History-specific minus stage-only | History-specific minus router favorite | Router favorite minus average | ESS median / minimum | Half-banks with ESS <10 |
|---:|---:|---:|---:|---:|---:|---:|
| 15 | 101 | -0.0400 | +0.0187 | -0.0126 | 743.8 / 8.6 | 1 / 48 |
| 15 | 102 | +0.0066 | +0.0229 | -0.0085 | 440.6 / 20.7 | 0 / 48 |
| 15 | 103 | +0.0673 | +0.0509 | +0.0033 | 732.0 / 30.9 | 0 / 48 |
| 15 | 104 | -0.0446 | -0.0144 | -0.0078 | 968.7 / 22.7 | 0 / 48 |
| 15 | 105 | +0.0316 | +0.0230 | +0.0201 | 760.9 / 75.2 | 0 / 48 |
| 30 | 101 | +0.0087 | -0.0140 | -0.0002 | 59.6 / 4.1 | 3 / 48 |
| 30 | 102 | -0.0009 | +0.0771 | -0.0528 | 115.3 / 1.1 | 4 / 48 |
| 30 | 103 | -0.0154 | +0.0407 | -0.0253 | 49.9 / 3.0 | 7 / 48 |
| 30 | 104 | +0.0648 | +0.0409 | -0.0103 | 128.8 / 4.8 | 4 / 48 |
| 30 | 105 | +0.0190 | +0.0065 | -0.0130 | 80.3 / 6.9 | 3 / 48 |

## Uncertainty in conditional returns

The diagnostic also estimates variation in relative probe values across histories after subtracting the stage-wide expert means and the history-wide mean return. The reported cross-product uses separate continuation halves, which removes the additive bias from ranking noise in a single half. Units are squared nats.

| Horizon | Between-history interaction | Histories with both posterior ESS ≥20 | History-specific minus stage-only for this subset |
|---:|---:|---:|---:|
| 15 | +0.0011 [-0.0010, +0.0031] | 118 / 120 | +0.0037 [-0.0561, +0.0635] |
| 30 | +0.0001 [-0.0014, +0.0017] | 96 / 120 | +0.0154 [-0.0290, +0.0599] |

The ESS threshold is a sensitivity analysis. It excludes some tightly concentrated histories and changes the population being estimated.

## Scoring, costs and reproducibility

This development-only audit uses fresh prefixes, likelihood-weighted posterior sampling on two separately drawn banks of 262,144 prior particles per prefix, paired observation and routing noise across the four alternatives, and full-horizon float64 sPCE with the truth in the denominator exactly once. Each posterior bank approximates the latent distribution given the prefix. ESS measures its concentration. Each posterior proposal bank is independent of the bank used for contrast scoring. For CPU scoring, contrasts with squared-residual negative log likelihood greater than that of the truth plus 48 are skipped. The score error is bounded by one million times exp(−48), below 1.5e−15 nats in exact arithmetic. Each checkpoint passed a numerical comparison against the project scorer on a small contrast bank. A separate cached-prefix test gave a maximum discrepancy below 9e−14 nats against the project scorer. Canonical scores and original policies are preserved. These are supplementary comparisons among interventions at one stage.

Total 240 fresh prefixes, 15,360 adaptive suffix trajectories, 179,280 simulated observations, zero parameter updates. Sum of measured diagnostic process elapsed times 585.8 seconds (concurrent cells, excludes model loading). Mac CPU only. Utilization, peak memory and standalone inference latency were unmeasured.

Source campaign: `v6_quadratic_routing_spce_seeds101_105_1211` on Sapelo2. The inputs consumed from each learned run are checkpoint.pt, config.yaml, manifest.json and status.json. The archived input layout is RECORDS_DIR/<seed>-0 for T=15 and RECORDS_DIR/<seed>-2 for T=30. Run from the project root. Repeat the command for both horizons and seeds 101–105.

```bash
bash run.sh --config configs/moe_sboed/v6/soft_mixture_audit.yaml --moe-sboed-v6 --soft-mixture-audit --method moe-sboed --records "$RECORDS_DIR" --experiments experiments --horizon 30 --seed 101
```

## Run records

- T=15, seed 101 — [12122026-1407-soft_mixture_audit_T15-moe-sboed](../experiments/12122026-1407-soft_mixture_audit_T15-moe-sboed/receipt.json)
- T=15, seed 102 — [12122026-1408-soft_mixture_audit_T15-moe-sboed](../experiments/12122026-1408-soft_mixture_audit_T15-moe-sboed/receipt.json)
- T=15, seed 103 — [12122026-1409-soft_mixture_audit_T15-moe-sboed](../experiments/12122026-1409-soft_mixture_audit_T15-moe-sboed/receipt.json)
- T=15, seed 104 — [12122026-1411-soft_mixture_audit_T15-moe-sboed](../experiments/12122026-1411-soft_mixture_audit_T15-moe-sboed/receipt.json)
- T=15, seed 105 — [12122026-1412-soft_mixture_audit_T15-moe-sboed](../experiments/12122026-1412-soft_mixture_audit_T15-moe-sboed/receipt.json)
- T=30, seed 101 — [12122026-1407-soft_mixture_audit_T30-moe-sboed](../experiments/12122026-1407-soft_mixture_audit_T30-moe-sboed/receipt.json)
- T=30, seed 102 — [12122026-1407-soft_mixture_audit_r2_T30-moe-sboed](../experiments/12122026-1407-soft_mixture_audit_r2_T30-moe-sboed/receipt.json)
- T=30, seed 103 — [12122026-1408-soft_mixture_audit_r2_T30-moe-sboed](../experiments/12122026-1408-soft_mixture_audit_r2_T30-moe-sboed/receipt.json)
- T=30, seed 104 — [12122026-1407-soft_mixture_audit_r3_T30-moe-sboed](../experiments/12122026-1407-soft_mixture_audit_r3_T30-moe-sboed/receipt.json)
- T=30, seed 105 — [12122026-1408-soft_mixture_audit_T30-moe-sboed](../experiments/12122026-1408-soft_mixture_audit_T30-moe-sboed/receipt.json)
