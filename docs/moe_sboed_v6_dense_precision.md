# Dense prior contrasts for late V6 training

Both seed-101 policies start with fresh weights, use the observed-history head and train independently. The full-horizon terminal sPCE and 0.5 local precision auxiliary from the preceding study stay in place. Every sPCE denominator contains one positive and independent draws from the original prior.

On 256 new diagnostic episodes (seed 734281), the learned policy's positive received more than 99% of the denominator mass in 146 cases with 8,000 contrasts and 49 with 64,000 nested contrasts. Uniform counts were 94 and 37. The positive mass measures saturation at a particular contrast count. It does not measure EIG.

Updates 1–10,000 use 8,000 prior contrasts for all 2,000 episodes. On each of the last 10,000 updates, 1,750 episodes use 8,000 contrasts and 250 use 64,000. All episodes receive equal weight in the loss. The late update optimizes an average of two full-horizon contrastive bounds. It does not approximate a 64,000-contrast bound for every trajectory. The policy, training episode count, update target, learning rate schedule and four-hour training limit match the preceding study. Finishing all updates costs 43.75% more negative likelihood evaluations than the constant-8,000 reference. Record actual updates and compute for capped runs.

Score both terminal checkpoints on the declared development bank and the original benchmark bank using the frozen full-horizon scorer, 2,000 cases and one million contrasts. Report learned minus independently trained Uniform, and each method minus its previous constant-8,000 checkpoint on the same cases. These paired intervals quantify case uncertainty for one training seed. The primary target remains learned-policy EIG above 13 nats. The original bank has been used in preceding studies.

From the worker checkout, export V6_STUDY_DIR (fresh absolute study directory), V6_PROJECT_DIR (worker project with benchmark assets) and V6_REFERENCE_DIR (the prior precision study with results.json). Run `bash scripts/slurm/v6_dense_precision.sh submit`. The runner calls the root run.sh entry point and records the jobs and source revision.
