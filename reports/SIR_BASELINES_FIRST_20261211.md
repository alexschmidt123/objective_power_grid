# SIR ODE baseline experiment

## Scientific question

How much information about the joint infection and recovery rates do five sequential infected-count measurements acquire? Random measures the value of an untrained schedule. Optimized Fixed measures the value of designing observation times offline. Comparing each adaptive policy with Optimized Fixed measures the additional benefit of adapting to observations.

## Common benchmark

| Setting | Predeclared value |
|---|---|
| Dynamics | Deterministic SIR ODE with population 500 and initial (S, I, R) = (498, 2, 0). Carry the state between successive observations. |
| Unknowns | Independent log(beta) ~ Normal(log(0.5), 0.5²) and log(gamma) ~ Normal(log(0.1), 0.5²). The rates have prior medians 0.5 and 0.1. |
| Design | T = 5 continuous observation times, through day 100. The first time and consecutive gaps are at least 0.1 day. Reserve room for all remaining observations. |
| Observation | Infected count plus independent Normal(0, 1) measurement noise. Adaptive methods receive only past chosen times and noisy observations. |
| Numerical reference | Float64 RK4 with at least 512 steps per interval and additional subdivisions when required by the registered solver. |
| Primary metric | Full-horizon finite-contrast sPCE in nats, evaluated with the same explicit SIR likelihood and the truth included once in the denominator. |
| Paired evaluation | Common 2,048 rate draws and noise sequences, 1,000,000 shared prior contrasts. Freeze the tensors and record hashes and policy RNG. Existing development seed 1001. Keep confirmation draws separate. |
| Reporting | EIG ± evaluation-case MCSE per method and seed. Report within-case paired differences against Fixed and DAD. For five independent training seeds, report across-seed variation separately. |
| Cost | Apply the newer SIR total four-hour ceiling per method/run, including preparation, training and evaluation. Report each component, device, precision, simulator work, peak memory, and single-design latency. Treat historical four-hour training-only runs separately. |

## Baseline sequence and comparison rules

1. Score Random on the common development bank. Its training cost is zero. A hardware-dependent evaluation time must be recorded on the actual evaluation device.
2. Start the trainable comparison at seed 101. Run Optimized Fixed and DAD with their registered direct sPCE objectives, RL-sBOED with its native sequential policy/replay updates, vsOED with its native variational posterior and actor–critic, and ScoreBED including score learning and initialization. Fixed uses one offline-optimized schedule; Random draws a fresh feasible schedule per case. Preserve the native schedules and report achieved updates and episodes under the cap.
3. Check both solver accuracy and bank identity across methods. Use the predeclared budget-eligible checkpoint, chosen independently of final EIG. Record any incomplete schedule or failed run as such. Assess finite-contrast resolution on separate development data before publication claims.
4. Start with T=5. Reserve T=10 as a separately authorized extension. The existing readiness plan identifies 101–105 as formal training seeds. Repeat only the trainable policies after the seed-101 comparison is feasible. Score Random once per common evaluation bank.

The old T=3 study, excluded interrupted campaigns, and alternate banks have separate provenance. The published native methods are adapted here to a deterministic ODE. The scope is the six baselines only. The five trainable baselines use the LabPC RTX 4090. Sapelo2 job 50984366 is reserved for training-free Random development evaluation after the location-finding handoff. Record evaluation hardware separately when comparing runtime. Check prior SIR receipts on LabPC for reusable compatible results before starting training.

Project references: configs/sir/sir_seed101_fourhour.yaml for benchmark and native method settings, reports/SIR_BASELINE_FIDELITY.md for adapters, src/research/sir_evaluation.py for scoring. The November 18 baseline readiness record supersedes the older training-only cost boundary.
