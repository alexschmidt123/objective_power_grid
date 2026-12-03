# V6 with four identically initialized experts

Each experiment starts from scratch. Once per history, the policy computes the same evidence for every expert. This includes the history summary, remaining budget, posterior mean and spread, and the four existing measurements of posterior geometry, predictive discrimination, Fisher sensitivity and future opportunity. Their bounded, history-dependent query modules are shared. Each expert sees the entire concatenated tensor. No expert receives an identifier, a private measurement, a different history or private random noise.

The four expert networks start with exact copies of one freshly sampled network, with separately allocated parameters and optimizer state. Each maps the common input through two 128-unit layers and nonaffine LayerNorm. The only input to the shared 128→32→design-dimension head is the soft weighted sum of these four outputs. The location-finding likelihood and frozen scorer are unchanged.

## How the experts can diverge

For a common input x, let f_j be expert j's features and let m = Σ_j g_j f_j. When all f_j coincide, every routing choice gives the same design and the exact antithetic routing credit is zero. For fixed gates the expert-j gradient through the mixture is g_j times the upstream gradient, multiplied by that expert's feature Jacobian. Initially the zero-mean router and identical outputs give this same relationship even when differentiating through the router's inputs. On a finite training batch, stochastic gates can therefore give different updates to the four copies. Once their outputs differ, alternative routing choices can change future observations and information gain. The router learns from the existing likelihood-conditioned adaptive suffix replay; the experts learn from the common terminal design objective.

The first 14,000 updates use equal weights in both methods. The final 6,000 use stochastic soft routing only for moe-sboed. The fixed-uniform control maintains symmetry throughout, up to numerical precision. Each run uses the same declared allowance and initialization protocol. A comparison to uniform measures the combined effect of stochastic routing and learned coordination. Parameter divergence or unequal gates alone cannot establish functional specialization, and the comparison alone cannot attribute an EIG gain specifically to learned routing.

## Reproduction

From the repository root, run the following CPU checks.

```sh
python -m unittest -v tools.tests.test_routing_specialization tools.tests.test_information_experts tools.tests.test_channel_coordination.TestCoordination.test_exact_two_stage_posterior_experiment
```

The project entry point is `bash run.sh --config configs/moe_sboed/v6/routing_specialization.yaml --moe-sboed-v6 --routing-specialization --method moe-sboed --help`. Use `--method moe-sboed-uniform` for the fixed control. It accepts the same horizon, estimator, profiling, receipt and frozen-bank options as the previous trainer. Use separate profile and full receipts for each horizon and method. The evaluation's four response RMS columns correspond to shared scientific measurements. They do not measure specialization of the learned experts.
