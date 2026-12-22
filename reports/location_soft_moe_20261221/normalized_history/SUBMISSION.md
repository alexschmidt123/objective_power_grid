# Normalized history Soft MoE on Sapelo2

Slurm accepted the ten H100 jobs below on December 21 at 10:41 p.m. Central. Each allocation runs the full normalized Soft MoE first, then a new uniform fit where needed, then dispatch-only and combine-only. Each fit gets fresh model and optimizer state, separate timing and scoring, and its own experiment directory. The 19 h 59 min Slurm ceiling applies to each allocation. The models never switch to uniform based on reward.

| Seed | T=30 job | T=15 job | T=30 uniform source | T=15 uniform source |
|---|---|---|---|---|
| 101 | 51290049 | 51290050 | 51238408 | 51238412 |
| 102 | 51290051 | 51290052 | 51277500 | 51290052 |
| 103 | 51290053 | 51290054 | 51277503 | 51290054 |
| 104 | 51290055 | 51290056 | 51277506 | 51290056 |
| 105 | 51290057 | 51290058 | 51277509 | 51290058 |

The 40 cells include 34 new fits and six independently trained uniform controls. At submission the collector verified four completed uniform policies. The remaining two were running or queued. CPU job 51290059 waits for all ten new allocations and the two outstanding controls. It requires all 40 verified results before reporting both horizons as complete. No model changes or restarts of prior runs were made.

## Protocol and costs

Use the [verified normalized router](CORRECTNESS.md), 20,000 terminal sPCE updates, 2,000 episodes per update and 16,000 training contrasts. Use the final checkpoint without selecting against the locked evaluation. Score 2,000 paired cases with one million prior contrasts and one positive truth. Use the registered T=15 view and original T=30 bank. Matched five-seed differences include training-seed SE and the separate SE over common evaluation cases after averaging across seeds. Forced uniform, shuffling and inherited single paths are inference-only checks.

The [collector](collect.py) checks archived protocol and checkpoint hashes, configuration equality, update counts, case vectors and replay. It refreshes summary_T15.json and summary_T30.json on Sapelo2 after each completed cell and at finalization. Preparation, disposable profiling and validation, fit time, scoring, peak memory, GPU samples and CPU measurements are retained separately. Batch-one design and simulated episode medians are CUDA-synchronized. Batch-16 throughput excludes scoring. The previous six controls and [prior development](../history/RESULTS.md) have separate costs. No new terminal results were available at submission.
