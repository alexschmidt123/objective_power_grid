# Paired location-finding study at 8k and 16k

Sapelo2 accepted these jobs on December 21, 2026 at 01:39 Central. All eight were queued at submission. The H100 timing and correctness pilot 51224973 runs first. Training depends on its success, and each cell independently checks its own contrast width on the GPU. The account was already using its eight concurrent GPU slots, so there was no reliable start time.

| T | Training contrasts | moe-sboed | moe-sboed-uniform |
|---|---|---|---|
| 15 | 8,000 | 51225222 | 51225223 |
| 15 | 16,000 | 51225224 | 51225225 |
| 30 | 8,000 | 51225226 | 51225227 |
| 30 | 16,000 | 51225228 | 51225229 |

All cells use seed 101, 20,000 updates, 2,000 episodes per update and the same four independently initialized experts. The two methods learn from scratch using only the terminal sPCE bound. The uniform arm fixes both dispatch and combination. No fine-tuning, inherited parameters or preliminary expert fitting is used. The [architecture](../../../docs/moe_sboed/soft_moe_sequential.md) is unchanged. This record supersedes the contrast counts, validation budget, timing rule and job IDs in the earlier study record.

## Execution and checks

The [batch script](../../../scripts/slurm/location_soft_moe_paired.sbatch) receives T, mode (full or uniform) and thousands of training contrasts (8 or 16). The submission explicitly overrides the generic 40-hour limit with 19 h 59 min per job. Eight jobs and the five-minute pilot request 159 h 57 min in total. Training has no four-hour early stop. Slurm still enforces each allocation. No partial fit counts as a completed result.

[prepare.py](prepare.py) derives both configurations from the same locked source in the job-local runtime. [inputs.sha256](inputs.sha256) fixes the source files. The existing private source archive and frozen draw files in the [original submission](../SUBMISSION.md) are required. The training likelihood uses float64 Triton kernels, adapted from the existing location kernel to give every trajectory its own contrasts. Both actions and observations receive derivatives through the full simulated path. Final scoring still uses the frozen scorer. Both widths use the same environment and simulator. Truth and observation noise streams are paired, with separate random draws for the alternative parameters. Different tensor sizes need not generate nested contrast banks.

CPU job 51225141 passed both widths, both routing modes and both horizons, including the independent likelihood and gradient tests for the learned model. GPU checks and throughput are pending. A successful pilot will report the mean time of the last four of six CUDA-synchronized optimizer steps for the learned 16k model at each horizon. Each cell also runs a disposable profiling process before fresh initialization. Neither timing projection includes all validation, I/O and evaluation costs. Compare actual training, preparation, GPU usage, CPU time and peak memory separately. The scripts also record rollout throughput, synchronized batch-one episode and last-design latency, and separate scoring time.

Earlier jobs 51223568–51223571 were cancelled before execution. The unused 32k option consumed 36 allocated CPU seconds for checks and no GPU time. Its GPU pilot was cancelled while pending. The 16k and paired CPU checks consumed 20 and 42 allocated CPU seconds respectively. The initial [study record](../SUBMISSION.md) describes earlier prototyping. No 32k training run was submitted.

## When results become available

Within each k8 or k16 cell, full-run points to a directory containing learning.jsonl and validation files at updates 1,000, 6,000, 14,000 and 20,000. Validation uses 128 independent development cases and 1,000,000 prior contrasts per case, using a common development seed across comparable cells. This is separate from the primary 2,000-case evaluation with 1,000,000 contrasts. The final T=30 evaluation uses the original frozen bank and T=15 uses its registered view. The positive truth enters the denominator once.

[collect.py](collect.py) checks the final checkpoint metadata, protocol and terminal score vectors. It writes summary.json with the learned-minus-uniform gap at each width and the 16k-minus-8k gap within each method and horizon. Paired case standard errors condition on the trained checkpoints and the evaluation bank. One training seed cannot establish variation across training seeds. Inspect the independently trained uniform comparison separately from inference-only ablations.

## Historical evidence

A December 17 pilot of a different shared-feature architecture evaluated seed 101 on an independent development bank with 2,000 cases and one million contrasts. T=15 terminal sPCE was 10.5754 (case SE 0.0524) for 8k and 10.3906 (0.0544) for 16k. The paired 16k-minus-8k estimate was −0.1849 nats (case SE 0.0484, approximate 95% interval −0.2798 to −0.0900). The 16k model gained 0.1105 more nats during its last five designs, yet finished behind. This does not establish the effect across seeds. Historical offline training took 6,364 s at 8k and 10,444 s at 16k. At T=30 the 16k pilot projected 21,422 s including overhead and never started full training. Source on Sapelo2 is reports/shared_features_16k_20261217/pilot/T15_seed101/development.json and the two budget.json files under that pilot. These development scores must stay separate from the new primary results.
