# Information-weighted probe coordinates and balanced routing stages

Seed 101, independent learned and uniform sPCE at horizons 15 and 30. Fresh initialization for both. Source base 263964817e16147cbe39c60d88d6de5d305bc779 with the five archived overlay files. The candidate patch is relative to the preceding query/Fisher overlay.

Three expert packets append physical query coordinates multiplied by u/(1+u). E2 uses predictive separation, E3 uses the trace of its bounded Fisher response, and E4 uses scenario-averaged prospective KL for initial queries and future conditional opportunity for adaptive queries. The information-weighted coordinates vanish at zero response. E4 returns zero on the last design. Four independent normalized 128-dimensional expert projections feed the shared nonlinear 128 → 32 → design head.

Replay stages use random permutations without replacement within each block of up to T independent episode groups. Each group still has marginal probability 1/T at each stage, preserving the T multiplier and expected replay length. Full adaptive replay, the likelihood-based routing credit, and case-indexed deployment SD 0.15 are preserved. The training logs include the fraction of episodes where the terminal true particle carries more than 99% of the contrast likelihood mass.

The established 14,000 + 6,000 design update schedule uses 2,000 fresh episodes and 2,000 training contrasts per update. H100 profile time is charged to each four-hour cell. The source snapshot and evaluation hashes are in source.sha256 and evaluation.sha256. CPU tests ran in 2.361 seconds and are recorded separately. Reproduce tests from the frozen source root with the following command.

```sh
python3 -m unittest -v tools.tests.test_information_experts tools.tests.test_channel_coordination.TestCoordination.test_exact_two_stage_posterior_experiment
```

The Slurm entry point is scripts/slurm/information_experts.sbatch. Indices 0, 1, 2 and 3 mean learned T15, uniform T15, learned T30 and uniform T30. Each index uses profile followed by full with its own fresh receipt directory and separately recorded charge. Prior costs and job states are in previous_costs.txt.
