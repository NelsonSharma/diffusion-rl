# Initial algorithm catalogue and action-space policy

## Phase 1 behavior and open questions

The extraction follows the pinned FlowRL computations. The catalogue below includes future work and requirements that still need verification.

- **DPMD** uses the minimum target Q for bootstrapping and mean online Q to weight reference-policy particles. The weighted squared epsilon error remains capped per element at 3 before weighting. Temperature optimization, critic EMA and reference copying after update index zero and every configured interval are retained. Evaluation selects by minimum Q. Best-of-one now keeps the entire action vector.
- **DPPO** computes old scores from the current actor and recorded chains before the epoch scan. Do not mutate the actor between sampling and training or reuse a rollout after updating. The returned mean score is diagnostic. It cannot replace the per-transition scores. Ratios use clipped log scores in [-5, 2], denoising discounts and a constant clip epsilon.
- **Sampler mismatch remains open.** The sampler can clip the clean-action estimate and injects no noise in the final reverse step. The score calculation uses an unclipped estimate and a Gaussian standard deviation floored at `min_logprob_denoising_std` even at the final step. Treat these as upstream training scores. Exact transition likelihood consistency has not been established.
- **Timeouts** follow FlowRL's GAE helper. It adds gamma times the current value on truncation, then cuts the trace on either flag. This approximates the timeout bootstrap using the current state even if a final observation is supplied. The sampler, behavior snapshot and timeout conventions need the Phase 2 audit before correctness claims.

## Scope and order

Use the pinned FlowRL implementations as the starting point, preserving their behavior before generalized refactoring. Compare with original papers and official implementations where appropriate. No claim of reproduction until verified. Paper year denotes publication or initial preprint as applicable.

| Algorithm | Learning | FlowRL agent file | Core model contract | Priority |
|---|---|---|---|---|
| DPMD | Off-policy mirror descent | agent/online/dpmd.py | continuous epsilon predictor and reference actor, scalar Q ensemble and temperature | First |
| DPPO | On-policy proximal policy gradients | agent/online/dppo.py | stochastic reverse transitions, epsilon predictor, scalar V | First |
| DACER | Off-policy direct Q optimization/entropy regulation | agent/online/dacer.py | differentiable diffusion actor, Gaussian return critic ensemble (mean, positive std) | Next |
| QVPO | Off-policy weighted variational learning | agent/online/qvpo.py | epsilon predictor, target actor and scalar Q ensemble | Next |
| QSM | Off-policy Q-score matching | agent/online/qsm.py | epsilon predictor, scalar Q ensemble differentiable in continuous action | Next |
| SDAC | Off-policy energy-based maximum-entropy learning | agent/online/sdac.py | epsilon predictor, scalar Q ensemble, reverse sample weighting | Next |
| iDEM | Off-policy energy matching adaptation | agent/online/idem.py | epsilon predictor, differentiable scalar Q ensemble; shares QSM critic logic | Next |

Paths above are relative to upstream flowrl/. Seven are intended for the initial catalogue, contingent on verification, not promises that every method has already been tested.

### DPMD
[Efficient Online Reinforcement Learning for Diffusion Policy (ICML 2025)](https://proceedings.mlr.press/v267/ma25d.html). Reweighted score matching for mirror descent. Preserve reference policy updates, target critic, temperature optimizer, sampled particles and weighting. Expose discount, EMA, number of particles/candidates, target KL, temperature learning rate, reference update frequency, additive noise, diffusion and optimizer settings. Do not confuse policy-space KL with discrete category KL.

### DPPO
[Diffusion Policy Policy Optimization (ICLR 2025)](https://arxiv.org/abs/2409.00588), [official implementation](https://github.com/irom-princeton/dppo). On-policy PPO over internal denoising transitions, not ordinary exact action-marginal PPO. Supports from-scratch configurations in official repo; pretrained policies are not required in our initial scope. Preserve chain likelihoods, behavior policy consistency, advantages, gamma and GAE lambda, denoising discount, clip parameters, value regression/optional clipping, minibatch/epoch settings, minimum transition std and gradient clipping as actually supported. DDPM likelihoods must match stochastic sampler including final-step handling and clipping. Other solvers cannot be offered without valid likelihoods. Extract generic PPO math helpers from upstream conventional PPO module without retaining its agent.

### DACER
[Diffusion Actor-Critic with Entropy Regulator (NeurIPS 2024)](https://arxiv.org/abs/2405.15177), [official JAX repo](https://github.com/happy-yan/DACER-Diffusion-with-Online-RL). Critic-guided actor update through generated actions; Gaussian distributional critic head predicts mean and positive standard deviation, not just scalar Q. Regulates additive action exploration noise using entropy estimated with a Gaussian mixture (scikit-learn in FlowRL). Expose entropy sampling and estimator parameters where legitimate, alpha initialization/LR, target entropy, noise scale, actor/alpha update periods, critic ensemble, discount/EMA, reward scale and diffusion/optimizer settings. No environment-specific entropy default; preserve original dimension-based convention unless explicitly varied/documented. Verify critic aggregation and distributional loss.

### QVPO
[Diffusion-based Reinforcement Learning via Q-weighted Variational Policy Optimization (NeurIPS 2024)](https://arxiv.org/abs/2405.16173), [official PyTorch repo](https://github.com/wadx2019/qvpo). Use Q-based weights on continuous action/noise training with behavior/evaluation candidate selection and entropy regularizer. Preserve target actor and critic semantics. Expose weight transformation, train/behavior/evaluation candidate counts, entropy term, discount/EMA, clipping and optimizer settings. Author repo may have later implementation changes: pin the version when comparing; distinguish paper from extensions.

### QSM
[Learning a Diffusion Model Policy from Rewards via Q-Score Matching (ICML 2024)](https://proceedings.mlr.press/v235/psenka24a.html), [official repo](https://github.com/escontra/score_matching_rl). Relates diffusion score/noise to critic gradient in continuous action. Critic backbone must be differentiable in action; preserve target selection, scaling, noise-level and score-matching objective. Expose temperature/Q-score scaling, candidate count, discount/EMA and noise/sampler options where supported.

### SDAC
[Efficient Online Reinforcement Learning for Diffusion Policy (ICML 2025)](https://proceedings.mlr.press/v267/ma25d.html). Energy-based score matching with reweighted reverse samples, critic-derived exponential weights, continuous maximum-entropy context. Preserve temperature, reverse sample count, action bounds, critic ensemble, discount/EMA, diffusion/optimizer settings. Do not reinterpret latent entropy as category entropy.

### iDEM
FlowRL adapts [Iterative Denoising Energy Matching](https://arxiv.org/abs/2402.06121) to policy optimization; agent subclasses QSM and uses weighted critic gradients over reverse samples. Preserve shared QSM critic logic and distinct actor update. Expose temperature, reverse-sample count and inherited parameters. Attribute the FlowRL adaptation accurately, not the original paper as a standalone online RL benchmark without verification.

## Future candidates (not initial work)

- DIPO ([2023 paper](https://arxiv.org/abs/2305.13122)): online critic action refinement.
- DIME ([ICML 2025](https://proceedings.mlr.press/v267/celik25a.html), [repo](https://github.com/ALRhub/DIME)): diffusion maximum-entropy RL. Distinct from iDEM.
Neither is present as a standalone agent in the inspected pinned FlowRL tree. Do not add until separately agreed; do not introduce specialized actor acceleration, flow-only policies or unrelated planning methods.

## Discrete actions: final policy (overrides earlier broad suggestions)

The actor always uses real-valued continuous diffusion. Native discrete action support or a discrete codec was not found in the audited FlowRL source. A general codec is NOT sufficient evidence of support. Initial release may legitimately support continuous actions only for every method. Only implement a discrete adaptation if existing mathematical objectives and probability semantics remain valid without significant new research conventions. Explicit supported capabilities per algorithm, default deny for unvalidated action types. No forced support; no discrete diffusion.

Candidate representations if justified: an N-dimensional continuous vector with argmax decoder for unordered N categories; scalar bin quantization ONLY for naturally ordered categories; categorical sampling from logits or embeddings only if the full learning law and data representation are explicitly valid. These are exploratory design options, not committed features. Do not add straight-through gradients, Gumbel-softmax relaxations, smooth invented Q surrogates, or pseudo-marginal likelihood/entropy conventions merely to support discrete action. MultiDiscrete/grouped conversion is optional future work. Never change a published method silently.

For a deterministic decoder g, environment behavior depends on a=g(z) while actor samples z in R^d. The induced latent transition and reward are P(s'|s,g(z)) and r(s,g(z)); exact latent Q equals Q(s,g(z)) and may be piecewise constant/discontinuous. Its derivatives and entropy generally differ from a discrete policy's. Latent differential entropy is not discrete Shannon entropy. Candidate argmax over Q-values in current code is best-of-N continuous sampling, not categorical decoding. A categorical critic output is a value-distribution head, not a categorical action policy.

| Method | Initial supported action scope | Discrete investigation |
|---|---|---|
| DPPO | Continuous only until verified | Best first candidate: optimize sampled latent reverse-chain probabilities with rewards of decoded actions, no derivative through g. Verify chain likelihood, behavior snapshot, clipping/final variance and action metadata. This is a latent-policy adaptation, not a proven discrete PPO implementation. |
| DPMD, QVPO | Continuous | Potentially investigate value-weighted sample optimization, but must show correct critic/input/regularization semantics on decoded actions; reject if substantial changes necessary. |
| DACER | Continuous | Do not force gradient or continuous entropy regulation across discrete decoder. |
| QSM, iDEM | Continuous | Do not invent action gradients across discontinuous decoder. |
| SDAC | Continuous | Do not change continuous energy/entropy and reverse-sampling interpretation without new analysis. |

Any approved discrete option must have algorithm-specific derivation, tests, declared constraints, and explicit documentation; preserve original continuous implementation as a distinct unchanged configuration. Record latent z, executed a, reward, next observation, and per-method data as appropriate. Neither replay nor PPO may substitute integer action for original continuous sample/chain. Do not expose discrete configuration until verified. This is a later milestone, not a gate for initial continuous release.
