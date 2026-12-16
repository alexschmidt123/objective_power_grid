# How the shared-prefix MoE chooses a sensor location

The December 16 location-finding run combines a shared-feature mixture of four experts with a design objective evaluated at two points in an episode. **Shared** describes how the experts feed one decoder. **Prefix** describes how much of the episode the trainer scores. T=15 and T=30 use separately trained checkpoints with the same architecture except for the history input width.

## One decision, from observations to action

Before decision t, the policy has the first t−1 sensor locations and observations. Each sensor location has two coordinates and produces one scalar observation. The unknown truth consists of two 2D source locations. At deployment the policy has access to its observed history, the trained model and its routing randomness. Source truth and later observations are available only to the simulator and training or evaluation code.

```mermaid
flowchart TD
  H["Past locations and observations"] --> ENC["History encoder, 128 features"]
  H --> B["Evidence encoder and 8-component posterior"]
  ENC --> EX["Four private expert networks, 128 features each"]
  EX --> P["Decode uniform weights and four soft expert preferences"]
  EX --> R["Router"]
  P --> R
  ENC --> R
  B --> R
  T["Fraction of horizon remaining"] --> R
  R --> G["Four positive weights summing to one"]
  G --> MIX["Weighted sum of four expert features"]
  EX --> MIX
  MIX --> HEAD["Shared decoder, 128 to 32 to 2"]
  HEAD --> X["Next 2D location, bounded to the square"]
  X --> Y["Take one measurement and append it to the history"]
```

| Component | What this checkpoint actually computes |
|---|---|
| Policy history encoder | Concatenates a one-hot step indicator, past design coordinates, and past observations, padded to T−1. Width is T+3(T−1), giving 57 at T=15 and 117 at T=30. Two dense ReLU layers map this to 128 features. |
| Four feature experts | Each has its own two dense 128→128 layers with ReLUs, then LayerNorm with no learned scale or bias. Each receives the same 128-dimensional history encoding and has independent parameters. All four execute at each learned-routing decision. |
| Belief model | A separate network embeds each observed location–measurement triple. It accumulates 127 features scaled by the square root of the observation count and appends log(1+count). An eight-component diagonal Gaussian mixture approximates the posterior over four source coordinates. The router receives four posterior means and four standard deviations. At the first decision it uses the prior. |
| Router context | Concatenates 128 history features, eight belief statistics and the fraction of the horizon remaining, making 137 inputs. A 137→64→130 network with SiLU produces a 128-dimensional direction for scoring features and a 2D direction for scoring shifts in physical location. |
| Shared decoder | Takes the weighted sum of the four normalized expert vectors. A 128→32→2 ReLU network and a coordinate-wise sigmoid produce the physical location through −4+8·sigmoid(output). The only input to the decoder is the mixed 128-dimensional vector. |

### How the gate sets its four weights

At one observed history, let f₁,…,f₄ be the expert feature vectors. The policy computes five candidate locations in a batched decoder call. The first uses weights (0.25, 0.25, 0.25, 0.25). Each of the other four gives one expert 0.40 and the other three 0.20. For expert i, the router uses the difference between its candidate location and the uniform location, divided by 4. These five calculations require zero additional observations.

Each expert is scored in two ways. The first is the dot product of its centered feature vector (fᵢ minus the mean of the four vectors) with the context’s 128-dimensional direction, scaled by 1/√128. The second is the dot product of its normalized physical displacement with the context’s 2D direction. The router adds these terms, bounds the resulting scores using 10·tanh(score/10), and projects them onto three orthogonal zero-sum logit coordinates. It adds Gaussian routing noise in those three coordinates, maps back to four logits, and applies softmax. The learned deployment uses routing standard deviation 0.15 and a fixed case-indexed noise stream.

For weights g₁,…,g₄, the final decoder input is g₁f₁+g₂f₂+g₃f₃+g₄f₄. Uniform inference fixes gᵢ=0.25. A single-pathway evaluation fixes one gᵢ=1 and the rest to zero. Both interventions rerun the whole adaptive experiment. Even fixed weights produce different actions as observations change the expert features.

## What gives the four experts different training signals?

Every expert participates in the common design objective. Each also has a private linear prediction head on its own normalized 128 features. The target sizes and meanings are specific to this two-source location task.

| Expert | Head outputs | Supervised quantity |
|---|---:|---|
| E1 · coarse location | 16 | Fraction of the two sources in each cell of a 4×4 spatial grid. Coordinate cut points are −1, 0 and 1. Two sources in different cells give target mass ½ in each. |
| E2 · hypothesis discrimination | 8 | Eight observed-prefix log-likelihood differences from 16 fixed candidate source configurations taken in pairs. The differences are scaled by prefix length and clipped for regression. |
| E3 · geometry | 5 | Two coordinates of the scaled source centroid and three terms based on squared x separation, x–y cross-product, and squared y separation. All five are invariant to permuting the sources. |
| E4 · future information | 1 | A discounted sum of subsequent changes in the learned posterior log density at the simulated truth. The discount is 0.9. It supplies a training label for the expert. |

The four private heads are used in training. During deployment it is the 128-feature vectors, upstream of those heads, that are mixed. The task labels encourage a division of labor. A claim that a particular expert improves design quality requires a measured intervention. Initial expert weights use independent seeds and a one-time deterministic calibration with 16 prior hypotheses and 288 one-step calibration cases. The manifest records zero inherited checkpoints.

### A worked example of E1’s spatial target

Draw vertical and horizontal lines at −1, 0 and 1 in the source-coordinate plane. Each axis has four intervals, so each of the 16 rectangles is one spatial cell. The outer intervals extend to infinity under the Gaussian source prior. The sensor has a separate design bound of [−4,4] in each coordinate.

Suppose the two hidden sources are A=(−1.4,0.6) and B=(0.3,1.7). The table shows E1’s training target for this simulated episode.

| y range / x range | x ≤ −1 | −1 < x ≤ 0 | 0 < x ≤ 1 | 1 < x |
|---|---:|---:|---:|---:|
| 1 < y | 0 | 0 | 0.5 (B) | 0 |
| 0 < y ≤ 1 | 0.5 (A) | 0 | 0 | 0 |
| −1 < y ≤ 0 | 0 | 0 | 0 | 0 |
| y ≤ −1 | 0 | 0 | 0 | 0 |

A cell containing one source gets ½ and a cell containing both gets 1. Its training label is the fraction of the two true sources in that cell. The code assigns each source a one-hot cell index, then averages their two vectors. With zero-based x and y bins i and j, the implementation uses index 4i+j. Swapping the identities of A and B preserves every entry.

E1 receives the observed history. The private linear head and softmax predict 16 fractions summing to one and use cross-entropy against this target. A predicted 0.30 in a cell means an expected count of 0.60 sources there. For example, a 60% chance of exactly one source and a 30% chance of exactly two sources can both yield 0.60 expected sources if the alternative is an empty cell. E1 therefore describes coarse marginal location information. During deployment the 128 features feeding this training head reach the shared decoder, which produces a continuous 2D sensor location.

### Scientific basis and choice of grid

The continuous sensing benchmark follows the source-localization experiment of Foster et al., who model noisy measurements from multiple sources whose signals attenuate with distance. They cite energy-based acoustic source localization by Sheng and Hu as physical motivation. [Foster et al., ICML 2021, §6.1](https://proceedings.mlr.press/v139/foster21a/foster21a.pdf#page=7) · [Sheng and Hu, IEEE Transactions on Signal Processing, 2005](https://doi.org/10.1109/TSP.2004.838930)

For region C, let N(C) denote its source count. The conditional expected fraction E[N(C) | history]/2 is the probability that a source chosen uniformly from the two falls in C. This is a normalized regional first moment. It is invariant to relabeling the sources. Logarithmic scoring gives the conditional cell probabilities as the optimal population prediction under the E1 loss. [Baddeley and Rubak, spatial point-process notes](https://spatstat.org/ECAS2019/notes/notes02.html) · [Gneiting and Raftery, JASA 2007](https://doi.org/10.1198/016214506000001437)

The 4×4 resolution, axis alignment, and cuts at −1, 0 and 1 are design choices in this implementation. The cuts correspond to the prior mean and one standard deviation on either side. The cited works support the localization problem and the statistical target. A controlled comparison with other partitions or with the E1 auxiliary loss disabled would be needed to attribute a terminal EIG benefit to this particular choice.

## What the prefix changes in training

Write Sₖ for the sequential prior-contrastive estimate of information after k observations. One training update selects one interior step k for the whole batch. The episode runs to T. The trainer accumulates likelihoods along that episode, saves the score at k, and continues accumulating through T. The batch design objective is

$$J = 0.90 \, \mathrm{mean}(S_T) + 0.10 \, \mathrm{mean}(S_k).$$

For T=15 and k=6, the first score uses all 15 measurements and the second uses the first six from the same experiment. Both evaluations reuse the same 10,000 prior contrasts per case. Each block of 14 updates at T=15 or 29 updates at T=30 visits every interior step once in shuffled order. The added term directly rewards informative earlier designs. Whether it improves the final score is an empirical question.

| Training signal | Parameters and data |
|---|---|
| Design objective | The history encoder, expert feature networks and shared design decoder receive gradients from the weighted prefix and terminal scores. |
| Router credit | The router has its own likelihood-conditioned policy-gradient update. At a sampled routing decision it compares the factual continuation with one whose routing perturbation is reversed at that decision, regenerating the subsequent adaptive path. The 90/10 formula is the design update. |
| Posterior loss | Fits the eight-component density to the simulated truth at the observed prefixes. Prefixes are weighted in proportion to their length. |
| Expert task losses | Each update samples 256 episode/stage pairs for the four auxiliary heads. Auxiliary gradients update the private expert and task-head parameters. They are scaled and norm-capped relative to the design gradient. |

The run uses 20,000 joint updates of 2,000 fresh episodes. The fourth expert’s 0.9 future-reward discount, the prefix design score’s 0.1 weight and the four auxiliary task weights are separate settings. Final benchmark EIG uses only the terminal score on 2,000 frozen cases with 1,000,000 prior contrasts.

## Parameter inventory

| Module | T=15 | T=30 |
|---|---:|---:|
| Policy history encoder | 23,936 | 31,616 |
| Four experts | 132,096 | 132,096 |
| Shared design decoder | 4,194 | 4,194 |
| Four training-only prediction heads | 3,870 | 3,870 |
| Belief model | 42,695 | 42,695 |
| Router | 17,282 | 17,282 |
| **Total** | **224,073** | **231,753** |

The frozen LabPC implementation is under `experiments/v6_original_shared_train10k_seed101_1214/labpc_eval_1215/source/src/research/moe_sboed/v6/`. The active trainer and configuration are in this experiment directory. [Prefix selection and design objective](train.py) · [Run configuration](shared_prefix_spce_10k.yaml) · [T=15 and T=30 results](T15_T30_baseline_comparison.md)
