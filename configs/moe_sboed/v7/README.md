# V7 strategy-based MoE-sBOED

V7 compares four ways to value the next experiment. Both methods start independently with the same parameters, posterior, continuation, candidate generator and training schedule. A single learned stochastic soft router or fixed weights of 0.25 combine the experts' normalized preferences. The policy samples one feasible candidate from the resulting distribution. The only routes to a physical measurement are the four strategy scores.

## Decision model

The location adapter constructs an eight-candidate slate with a scrambled Sobol design and a case-specific shift in the feasible box. That slate remains available throughout the episode. Candidate locations have continuous support across episodes. Within one episode actions are restricted to this finite slate. The trainable components are an eight-component Gaussian-mixture posterior conditioned on the observed history, a full-horizon continuation policy, a shared scalar temperature bounded between 0.5 and 2 nats, and the learned variant's router. The empty history uses a prior cubature rule. All training starts from fresh parameters.

For planning, nodes represent the entire latent vector. The conditional Gaussian likelihood induces five possible observation bins per experiment. Edges are based on the current predictive mean and standard deviation and are held fixed within each planning calculation. Physical simulation, density training, and final scoring use the original continuous observations. The four scores are expected information in nats.

1. Greedy scores the immediate mutual information for every candidate.
2. Batch-informed adds the best expected information from a second experiment chosen before seeing the first outcome.
3. Short-horizon adaptive adds the expected information obtained by choosing the best second experiment separately for each possible first outcome.
4. Full-horizon adaptive evaluates each first candidate through all remaining stages. Eight fixed common quasi-Monte Carlo scenarios drive prospective observations and belief updates. At intermediate stages a learned continuation chooses from the slate using only its prospective belief. Its last decision maximizes immediate information. The continuation is initialized to the greedy rule and fits centered full-rollout values from this run. For two remaining decisions the exact two-step adaptive calculation is available. For one decision all scores agree candidate by candidate.

The first three calculations are exact for the finite planning model. The full rollout is an approximation to information under its continuation, with no optimality guarantee. The planner accepts a finite conditional channel; the supplied location adapter assumes a static latent state and scalar Gaussian observations. Extension to dynamical systems requires a state-transition and observation adapter.

## Training and routing credit

The direct design objective is terminal sPCE or terminal variational BA. Discrete candidate choices use a score-function gradient, the sampled terminal return times the sum of log-probability gradients for the executed candidates, with an independent leave-one-out baseline. The posterior density uses detached simulated truth/history pairs. Continuation fitting uses detached rollout targets. BA retains the existing on-policy and broad-design posterior validation gate.

For the sampled routing stage, let p+ and p− denote the probabilities assigned to the **executed candidate** under opposite Gaussian routing innovations. They include all four expert preferences. Under the symmetric sign prior its conditional mean is (p+ − p−)/(p+ + p−). Multiply this by the remaining gain, the Gaussian innovation, and T/σ. Remaining gain is the terminal-to-prefix particle KL for sPCE or the terminal-to-prefix log-density change at the simulated truth for BA. Training uses only factual observed designs and observations. Conditional on the executed candidate, the sign has no other pathway into the likelihood, the next policy state, or subsequent decisions. This permits exact marginalization over the two signs for this discrete policy. If a later version feeds gate weights directly into its next state, this argument requires re-derivation.

The paired deployment protocol preserves the inherited case-indexed Gaussian stream. A separate fixed case-indexed stream supplies categorical and slate draws. Evaluation retains the frozen 2,000-case float64 scorer and 1,000,000 prior contrasts.

## Verification and execution

Run from the project root.

```sh
python -m unittest -v tools.tests.test_v7_strategies
bash run.sh --moe-sboed-v7 --help
```

The screening test has twelve equiprobable hypotheses. Each precise instrument is informative in one group. The screening experiment reveals the group. With one step left the precise instrument wins. With two steps and adaptive follow-up the screen wins and the pair recovers log(12) nats. The batch expert's screening value is only log(2) + 0.5 log(6). A separate three-step test enumerates all latent states and verifies full-horizon scores under a specified continuation. Other tests exercise the conditional routing identity, factual sPCE/KL, discrete design gradients, matched initialization, case RNG, both estimators and both horizons.

The Slurm entry point accepts a new receipt directory, method, horizon, and estimator. Example for an authorized production allocation:

```sh
sbatch scripts/slurm/strategy_v7.sbatch "$HOME/v7-t30-learned-receipts" moe-sboed 30 spce
```

Profiling, training and evaluation share one four-hour H100 allocation. The script checks the measured projection before starting the predeclared 20,000 updates of 2,000 fresh episodes. The sPCE run uses 8,000 training contrasts. Planning is expensive. At T=30 the default slate and scenario counts require 27,776 hypothetical binned observations per real episode. Receipts record planning queries, rollout cost, training counts and synchronized timings. CPU unit tests and a four-episode GPU smoke update establish executability. They do not establish H100 budget feasibility, posterior validation, a trained EIG, functional coordination benefits or superiority over a differentiable gate.
