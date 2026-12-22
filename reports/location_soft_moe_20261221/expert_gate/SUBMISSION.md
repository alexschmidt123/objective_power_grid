# Expert-response routing comparison on Sapelo2

Both approved location-finding jobs were pending at 4:24 p.m. Central on December 21, 2026. The [job IDs](jobs.tsv) and [protocol](PROTOCOL.md) identify the two runs. Both use T=30, 16,000 training contrasts, seed 101 and 20,000 fresh updates. The primary evaluation uses the same frozen bank as the completed uniform and full Soft MoE policies. The benchmark for independently trained uniform is 12.8229 ± 0.0308 nats and the previous full model scored 12.8020 ± 0.0313. These are case SEs.

| Gate | Job | Tentative start in Central time |
|---|---|---|
| Adaptive expert-response attention | 51269565 | Dec 21, 5:16 p.m. |
| Stage-only gate | 51269566 | Dec 22, 8:16 a.m. |

Slurm estimates can shift. Each job requests one H100 for up to 19 h 59 min and must pass its CUDA verification before profiling and training. The collector writes paired differences to summary.json in the study directory on Sapelo2. A result requires a completed fit and verified primary scores. Final analysis also requires the inference controls.

## Implementation checks and costs

LabPC and GitHub matched at [2814b47c](https://github.com/alexschmidt123/objective_power_grid/commit/2814b47c82665c15202db4a29e0f32dbd5951bc2). UbuntuPC SSH timed out. The first [CPU check](test-51265991.log) on d2-3 timed out without a test result after 612 allocated seconds. Slurm then marked the node drained. No GPU fit was started by that attempt. The same code [passed on d2-4](test-51269564.log), using two allocated CPU cores for 33 seconds. The largest independent gradient discrepancy was 4.27 × 10⁻¹⁴. In the disposable test with all design coordinates held fixed, varying observations changed the adaptive gate at a single stage with mean within-stage SD 0.000245. The stage-only gate had zero variation. Both started with identical decisions and weights of 0.25. This confirms sensitivity, and the EIG comparison is still pending.
