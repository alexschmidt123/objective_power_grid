# Posterior-mixture design for location finding

At the empty history the density is exactly the benchmark prior, two independent
standard-normal 2D locations. After each observed design and scalar signal, the
encoder updates a sum of measurement embeddings. Four independently initialized
64/64 tanh experts use this history and the stage to predict four joint Gaussian
components. Each has a full covariance in orthonormal midpoint and difference
coordinates. Averaging each density over both source orderings enforces
exchangeability. Coordinates have unit absolute Jacobian. Each expert describes
both sources, and several components can describe alternative explanations.

The learned softmax or fixed quarter weights define one normalized posterior
density. The same weights combine four design features. Each expert generates
its design features from its component's label-invariant moments and the
remaining horizon. A single shared linear output maps the blend to one bounded
sensor location. The design readout has no direct raw-history connection.
The model learns from scratch with a fixed known prior. The roles generalize
conceptually. The latent coordinates, exchangeability and density implemented
here are specific to the two-source benchmark.

## Training and measurement

For each simulated episode the terminal criterion is log q(theta | history_T)
minus log p(theta). Its expectation lower-bounds policy EIG by the expected KL
from the true posterior to q. It also equals the telescoped sum of changes
in log density starting at the prior. A pathwise gradient through the
differentiable simulator updates the design parameters. This differs from the
older shared actor–critic. There is no critic, exploration-noise likelihood
ratio or partition of free policy features into reward and value channels.

The joint objective adds the average posterior log density of the simulated
truth over nonterminal measurement prefixes, with weight one. For this term,
the measured designs and observations are detached before encoding. It fits
the density and gives no direct gradient to the action head from early rewards.
The terminal term fits the density and optimizes all decisions over the entire
horizon. The shared encoder, density experts and learned gate serve both uses,
so density supervision can indirectly change the policy. A poor variational
approximation can still favor easily approximated posteriors. Specialization
and improved EIG are empirical questions.

Run each method with the same configuration and a separate run directory under
the normal experiment launcher. Evaluation uses the existing frozen baseline
scorer, routing file and case bank. Compare existing baseline case vectors.
The supplementary posterior check uses 512 fresh prior/noise draws, independent
of the scoring bank, at stages 0, 1, 15 and 30. It reports held-out log density,
gain over the prior, a shuffled-history control and sample-based marginal 90%
highest-density coverage (128 posterior draws per history). Marginal coverage
alone can look correct for a model that always returns the prior.

```bash
cfg=configs/moe_sboed/v6/posterior_mixture_seed101.yaml
bash run.sh --moe-sboed-v6 --config "$cfg" --seed 101 --method moe-sboed
bash run.sh --moe-sboed-v6 --config "$cfg" --seed 101 --method moe-sboed-uniform
# Use the directory printed by the matching training command.
bash run.sh --moe-sboed-v6 --config "$cfg" --method moe-sboed --evaluate --run-dir "$learned_run"
bash run.sh --moe-sboed-v6 --config "$cfg" --method moe-sboed-uniform --evaluate --run-dir "$uniform_run"
```

## Identical expert initialization control

Use `configs/moe_sboed/v6/posterior_mixture_identical_seed101.yaml` with
either routing method in the commands above. Every expert starts with an
exact copy of the first fresh expert's density and design parameters. All
four own their weights and train on the common batch. Both configurations
draw the same initial encoder, head and (for learned routing) router for a
given seed. The objective and frozen evaluation protocol are identical.

With the initial quarter weights, identical expert outputs and deterministic
symmetric updates, the experts can remain identical. In exact arithmetic the
router has no initial expert preference to learn. This control tests whether
starting differences matter. It introduces no expert-specific noise.
