# V6 source and run provenance

Each revision is recoverable independently from Git history. The base is `263964817e16147cbe39c60d88d6de5d305bc779`. The following commits and directories correspond to the Sapelo2 development sequence.

| Revision | Source commit | Campaign directory |
|---|---|---|
| 128-dimensional heterogeneous experts | 377c7b8 | information_experts_128 |
| Physical query coordinates and bounded Fisher responses | 1b09eac | query_fisher_repair |
| Information-weighted probe locations and balanced replay stages | fedb68e | probe_coordinates_balanced_stages |
| Static evidence accumulation and specialized initial commands | 88d1dad | evidence_specialists |
| Predictive overlap and directional remaining uncertainty | 1e959d4 | CPU verification only |
| Prior-optimized expert commands | de82f60 | prior_optimized_queries |

The production entry point is `python -m tools.moe_sboed.v6.information_experts`. Run it from the checkout root. The Slurm wrapper is `scripts/slurm/information_experts.sbatch`. Saved campaign scripts and formatters reproduce the original Sapelo2 directory conventions. They expect their per-campaign receipt directories, prior reports and externally stored evaluation bank. In the archived staging script, `predecessor.patch` and `candidate.patch` were used to deploy changes before publication. A checkout at the final source commit already contains both sets of changes. The historical methods and runs use different configuration files; use the source commit associated with the target run.

From the final checkout, verify the version used for production with these commands.

```sh
sha256sum -c tools/moe_sboed/v6/campaigns/prior_optimized_queries/source.sha256
python -m unittest -v tools.tests.test_information_experts tools.tests.test_channel_coordination.TestCoordination.test_exact_two_stage_posterior_experiment
```

V2, V4 and canonical V5 are continued-training development references. Each V6 and V6-Uniform production cell starts from scratch. The files prior-queries.json and prior-comparison.json contain known-prior initialization calculations, before training. The comparison stores the old and selected criterion values in that order. Completed development comparisons are under reports. Checkpoints, raw cases, and the canonical evaluation bank are stored outside Git.
