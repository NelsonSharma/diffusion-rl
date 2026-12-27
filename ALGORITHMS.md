# Initial algorithm catalogue and action-space policy

## Continuous diffusion and DPPO

All seven agents predict epsilon. For a continuous noise schedule with coefficients a(t) and s(t), forward noise gives `x_t = a(t) x_0 + s(t) epsilon`, with `a² + s² = 1`. The default K-step grid is uniform from 0.001 to 0.9946 for cosine and to 1 for linear. All agents support both schedules. Off-policy actors default to cosine. The reverse scan runs from i = K to 1. Define `bar_i = a(t_i)²`, `alpha_i = bar_i / bar_(i-1)` and `beta_i = 1 - alpha_i`. The reverse mean uses FlowRL's DDPM coefficients on the current noisy action and the predicted clean action. With `clip_sampler=True`, sampling clips the clean estimate before computing this mean. No final action clamp is applied. Even with clipping, outputs can exceed the configured bounds.

Let f denote the positive `min_logprob_denoising_std` and let `u_i` equal sqrt(beta_i) for i > 1 and zero at i = 1.

| DPPO transition mode | Sampling | Score for each recorded transition |
|---|---|---|
| `flowrl` (default) | Standard deviation u_i, deterministic final step conditional on its input | Recompute the mean without clipping the clean estimate. Use max(sqrt(beta_i), f) even on the last step. Sum coordinate log densities, then clamp the score to [-5, 2]. |
| `matched_gaussian` (opt-in) | Standard deviation max(u_i, f), including f on the final step | Use the same mean, clipping and standard deviation as sampling. Sum coordinate log densities with no score clamp. |

Only the matched mode computes the actual conditional Gaussian log density at every transition. The default retains FlowRL's surrogate scores for reproducibility. Neither computes a marginal action likelihood. Matched mode changes the sampling distribution and can generate unbounded actions. Large policy shifts or very small floors can cause extreme ratios. Use the same mode, floor and actor throughout collection.

DPPO uses `exp(new_score - behavior_score)` for each transition. An unchanged actor gives a ratio of one up to roundoff. The scalar state-value baseline, optional advantage normalization, per-step discount `gamma_denoising ** (K-1-k)` for generation index k, constant PPO ratio clipping, optional clipped value regression and optimizer gradient clipping remain as in FlowRL. Saved scores replace Phase 1 rescoring at update time. [Rollout metadata and timeout handling](DESIGN.md#dppo-rollout-metadata) are required in both modes.

The [optional U-Net and transformer](DESIGN.md#conditional-vector-denoisers) replace only the function estimating epsilon. Each invocation maps a single noisy vector and its time and observation context to A coordinates. Action patches are internal features. The number of reverse transitions, joint score over A coordinates, particle weights and critic inputs retain their existing meanings. DPPO still needs deterministic predictions at fixed parameters and inputs.

Optional [action conversion](DESIGN.md#action-coordinates) operates outside the policy. A clipped or rescaled execution action must never replace the raw DPPO endpoint in a rollout. Off-policy replay uses critic coordinates. DACER retains its algorithm-specific final clamp after DDPM sampling.

## Schedule settings

Use the same diffusion config for forward noising, sampling, reference policies and DPPO rescoring. The reverse grid is `t_min + (t_max - t_min) * (i/K)^t_schedule_n` for i from 0 to K. The exponent must be positive and defaults to 1. DPMD still draws forward training times uniformly between the endpoints. Changing the exponent only changes the reverse grid.

- For `noise_schedule="linear"`, positive `beta0` and `beta1` default to 0.1 and 20. The signal is `exp(-beta0*t/2 - (beta1-beta0)*t²/4)`.
- For `noise_schedule="cosine"`, nonnegative `cosine_s` defaults to 0.008. The signal is `cos(π(t+s)/(2(1+s))) / cos(πs/(2(1+s)))`.
- Set only the chosen schedule's coefficients. Require `0 < t_min < t_max`, with `t_max` at most 0.9946 for cosine (FlowRL's clipping threshold) or 1 for linear. Squared signal coefficients must remain strictly decreasing and inside (0,1) in float32. The constructor rejects degenerate grids.
- The optional settings change coefficients within the same DDPM equations. The DPPO clipping radius remains `clip_epsilon` at every transition. The pin's commented-out schedule fields `clip_epsilon_base` and `clip_epsilon_rate` are unsupported.

[Adam schedules](DESIGN.md#optimizer-settings) count updates of their own parameter group. They leave the diffusion grid, DPPO clipping radius, target periods and delayed-update decisions unchanged.

## DPMD update

The critic bootstraps from the smaller of two target Q estimates at a single next action from the online actor. Only true terminals suppress bootstrapping. The actor samples reference-policy particles, adds configured noise and weights particles by the softmax of the mean online Q divided by temperature. The weights are scaled by particle count before averaging the squared epsilon error capped at 3 per element. Temperature optimization uses the stabilized particle entropy, target KL and log particle count. Critic targets use EMA. Reference parameters are copied after update index zero and at each configured interval. Best-of-N evaluation ranks whole vectors by the lower twin Q and remains stochastic.

See [source and paper comparisons](UPSTREAM.md#phase-2-comparisons) for the differences among these implementations and the original papers.

## Phase 4 update contracts

The five additions follow the [pinned FlowRL versions](UPSTREAM.md#phase-4-cross-checks). They use the external [off-policy interface](DESIGN.md#additional-off-policy-agents). The scalar critics regress the one-step backup `r + discount * (1-terminal) * min Q_target(next_obs, next_action)` using mean squared error. QVPO selects a target-actor candidate. QSM, iDEM and SDAC draw one online-actor next action. Critic targets track the updated critic with the configured EMA rate. DACER has a separate distributional loss.

### DACER

Each twin predicts a mean and a softplus scale. Draw target returns using independent Gaussian noise clipped to ±3 standard deviations. Apply reward scaling without mutating the input batch. The mean backup uses the lesser target mean. Bound the sampled backup to within three running standard deviations of each online mean and stop its gradient. For predicted mean m and scale s, let d be the detached scale floored at 1e-6, R the previous running scale, H the Huber loss with threshold 50, y the mean backup and b the bounded sampled backup. Average the following per critic and sum the two losses.

```text
clip(R² / (d² + 0.1), 0.1, 10) * (H(m,y) + s * (d² - H(stop_gradient(m),b)) / (d + 0.1))
```

The running scale starts at 1 and tracks the mean predicted scale with the critic EMA rate. On actor updates, differentiate through the DDPM scan to maximize the smaller pre-update online mean. The actor loss uses the generated vector before exploration and final clipping. Sampling for the backup and entropy adds `exp(log_alpha) * noise_scaler` times standard Gaussian noise, then clips actions. Fit a full-covariance Gaussian mixture per state. The entropy surrogate sums the categorical weight entropy and weighted Gaussian entropies, then averages over states. Optimize `log_alpha * (entropy - target_entropy)` on the post-actor samples. This surrogate is not an exact mixture or action log density.

**Open discrepancy.** The pin reduces the critic axis before comparing rows 0 and 1 of the minimum means. This picks the first or second critic's sampled returns for the entire batch, so the scale loss depends on row order. For one row, both indices resolve to row zero and the second sample wins. Phase 4 reproduces this behavior for source comparison. The authors select the sample from the lower-mean critic separately per transition. Changing the pin's selection requires owner review. The regression case in [test_online.py](tests/test_online.py) demonstrates the difference.

### QVPO

For each state, generate training candidates with the online actor. Use the **mean** of pre-update online twin Qs, select the best full vector and weight by its Q minus the candidate average. Track global candidate Q mean and standard deviation with rate 0.001 from initial ones. They are diagnostics only. FlowRL's `misc/weights*` diagnostics summarize the selected Q values. The loss uses the advantages. Append uniform samples on [0,1) with repeated advantages multiplied by the entropy coefficient for nonnegative coefficients. Zero therefore still changes the averaging denominator. Fit weighted epsilon MSE over the combined batch. Track both the new actor and critic with EMA. The target backup ranks by **minimum** target Q. Public behavior draws once, irrespective of the backup candidate count. Evaluation with one candidate keeps [B,A] using the shared DPMD selection path.

### QSM, SDAC and iDEM

Write the noisy replay action as `x = a * action + s * epsilon` with positive signal a and noise s. Temperatures are positive. All three fit epsilon predictors on noisy replay data.

- **QSM** computes g, the action gradient of mean twin Q at x using the just-updated target. The epsilon target is `-s * g / (temp * (mean(abs(g)) + 1e-6))`. The scale averages all examples and coordinates.
- **SDAC and iDEM** draw R Gaussian proposals z truncated so `u = (x + s*z)/a` stays within the reverse bounds. Replace NaNs in the truncated noise with independently drawn, clipped normal noise as in the pin. Normalize weights over the proposal axis per observation.
- **SDAC** uses minimum pre-update online Q at u. With `w = softmax(Q / temp)`, minimize the mean of `w * (epsilon_pred + z)²` across proposals, batch and coordinates. Preserve the extra factor 1/R from the mean after normalization.
- **iDEM** uses the newly updated minimum target Q and its action gradient g at u. Set `c = temp * (mean(abs(g)) + 1e-6)` across all proposals, examples and coordinates. Fit `-(s/a) * sum(softmax(Q/c) * g/c)` with the sum over proposals. Pairwise minimum preserves the equal-gradient tie case under JIT. The underlying energy sampling paper does not define this RL agent.

QSM and iDEM add Gaussian exploration noise only for public behavior draws. FlowRL uses the post-sampling key for this draw and retains it for the next split. This reuse is a reproducibility limitation. A fresh split would change the fixed-seed behavior stream.

## Scope and order

Use the pinned FlowRL implementations as the starting point, preserving their behavior before generalized refactoring. Compare with original papers and official implementations where appropriate. No claim of reproduction until verified. Paper year denotes publication or initial preprint as applicable.

| Algorithm | Learning | FlowRL agent file | Core model contract | Priority |
|---|---|---|---|---|
| DPMD | Off-policy mirror descent | agent/online/dpmd.py | continuous epsilon predictor and reference actor, scalar Q ensemble and temperature | First |
| DPPO | On-policy proximal policy gradients | agent/online/dppo.py | stochastic reverse transitions, epsilon predictor, scalar V | First |
| DACER | Off-policy direct Q optimization/entropy regulation | agent/online/dacer.py | differentiable diffusion actor, Gaussian return critic ensemble (mean, positive std) | Phase 4 |
| QVPO | Off-policy weighted variational learning | agent/online/qvpo.py | epsilon predictor, target actor and scalar Q ensemble | Phase 4 |
| QSM | Off-policy Q-score matching | agent/online/qsm.py | epsilon predictor, scalar Q ensemble differentiable in continuous action | Phase 4 |
| SDAC | Off-policy energy-based maximum-entropy learning | agent/online/sdac.py | epsilon predictor, scalar Q ensemble, reverse sample weighting | Phase 4 |
| iDEM | Off-policy energy matching adaptation | agent/online/idem.py | epsilon predictor, differentiable scalar Q ensemble; shares QSM critic logic | Phase 4 |

Paths above are relative to upstream flowrl/. All seven have synthetic CPU coverage. The table describes the original integration order.

### DPMD
[Efficient Online Reinforcement Learning for Diffusion Policy (ICML 2025)](https://proceedings.mlr.press/v267/ma25d.html). Reweighted score matching for mirror descent. Preserve reference policy updates, target critic, temperature optimizer, sampled particles and weighting. Expose discount, EMA, number of particles/candidates, target KL, temperature learning rate, reference update frequency, additive noise, diffusion and optimizer settings. Do not confuse policy-space KL with discrete category KL.

### DPPO
[Diffusion Policy Policy Optimization (ICLR 2025)](https://arxiv.org/abs/2409.00588), [official implementation](https://github.com/irom-princeton/dppo). On-policy PPO over internal denoising transitions, not ordinary exact action-marginal PPO. Supports from-scratch configurations in official repo; pretrained policies are not required in our initial scope. Preserve chain likelihoods, behavior policy consistency, advantages, gamma and GAE lambda, denoising discount, clip parameters, value regression/optional clipping, minibatch/epoch settings, minimum transition std and gradient clipping as actually supported. Exact DDPM likelihoods require matched sampling, including final-step handling and clipping. Other solvers cannot be offered without valid likelihoods. Extract generic PPO math helpers from upstream conventional PPO module without retaining its agent.

### DACER references
[Diffusion Actor-Critic with Entropy Regulator (NeurIPS 2024)](https://arxiv.org/abs/2405.15177), [official JAX repo](https://github.com/happy-yan/DACER-Diffusion-with-Online-RL). Critic-guided actor update through generated actions; Gaussian distributional critic head predicts mean and positive standard deviation, not just scalar Q. Regulates additive action exploration noise using entropy estimated with a Gaussian mixture (scikit-learn in FlowRL). Expose entropy sampling and estimator parameters where legitimate, alpha initialization/LR, target entropy, noise scale, actor/alpha update periods, critic ensemble, discount/EMA, reward scale and diffusion/optimizer settings. No environment-specific entropy default; preserve original dimension-based convention unless explicitly varied/documented. Verify critic aggregation and distributional loss.

### QVPO references
[Diffusion-based Reinforcement Learning via Q-weighted Variational Policy Optimization (NeurIPS 2024)](https://arxiv.org/abs/2405.16173), [official PyTorch repo](https://github.com/wadx2019/qvpo). Use Q-based weights on continuous action/noise training with behavior/evaluation candidate selection and entropy regularizer. Preserve target actor and critic semantics. Expose weight transformation, train/behavior/evaluation candidate counts, entropy term, discount/EMA, clipping and optimizer settings. Author repo may have later implementation changes: pin the version when comparing; distinguish paper from extensions.

### QSM
[Learning a Diffusion Model Policy from Rewards via Q-Score Matching (ICML 2024)](https://proceedings.mlr.press/v235/psenka24a.html), [official repo](https://github.com/escontra/score_matching_rl). Relates diffusion score/noise to critic gradient in continuous action. Critic backbone must be differentiable in action; preserve target selection, scaling, noise-level and score-matching objective. Expose temperature/Q-score scaling, candidate count, discount/EMA and noise/sampler options where supported.

### SDAC
[Efficient Online Reinforcement Learning for Diffusion Policy (ICML 2025)](https://proceedings.mlr.press/v267/ma25d.html). Energy-based score matching with reweighted reverse samples, critic-derived exponential weights, continuous maximum-entropy context. Preserve temperature, reverse sample count, action bounds, critic ensemble, discount/EMA, diffusion/optimizer settings. Do not reinterpret latent entropy as category entropy.

### iDEM
FlowRL adapts [Iterated Denoising Energy Matching](https://arxiv.org/abs/2402.06121) to policy optimization; agent subclasses QSM and uses weighted critic gradients over reverse samples. Preserve shared QSM critic logic and distinct actor update. Expose temperature, reverse-sample count and inherited parameters. Attribute the FlowRL adaptation accurately, not the original paper as a standalone online RL benchmark without verification.

## Future candidates (not initial work)

- DIPO ([2023 paper](https://arxiv.org/abs/2305.13122)): online critic action refinement.
- DIME ([ICML 2025](https://proceedings.mlr.press/v267/celik25a.html), [repo](https://github.com/ALRhub/DIME)): diffusion maximum-entropy RL. Distinct from iDEM.
Neither is present as a standalone agent in the inspected pinned FlowRL tree. Do not add until separately agreed; do not introduce specialized actor acceleration, flow-only policies or unrelated planning methods.

## Phase 7 derivation for decoded DPPO

**Question.** Can we keep the continuous DPPO learning law when the caller executes a category? Consider a single fixed deterministic map g from a finite-dimensional real vector to one category. The caller must associate the reward, next observation and boundary flags with the actual execution of g. Assume a fixed category ordering and parameter-independent task dynamics and decoding.

### Latent policy and reward

At observation s write the reverse chain in generation order as C = (x_K, …, x_0), z = x_0 and a = g(z). Its density and the probability of executing category j are

```text
pθ(C | s) = φ(x_K) ∏_{i=K,…,1} qθ,i(x_{i−1} | x_i,s)
πθ(j | s) = ∫ 1{g(x_0)=j} pθ(C | s) dC.
```

Here φ is the parameter-independent standard normal. The induced transition and reward kernel at C is the task kernel at g(x_0). Integrating over C therefore gives the same distribution of rewards and next observations as drawing from πθ. Under the usual differentiability and integrability conditions, for fixed integrable reward f(s,a) the likelihood-ratio identity gives

```text
∇θ E[f(s,g(x_0)) | s] = E[f(s,g(x_0)) ∑ᵢ ∇θ log qθ,i(x_{i−1} | x_i,s) | s].
```

The derivative acts on the density at fixed recorded samples. No derivative of g is needed. The same factorization applies to trajectories, with the task kernel contributing no policy score. A state-only baseline has zero expected score contribution. Timeouts and terminations keep the existing GAE rules. These facts justify a latent policy with a scalar state value. They do not make finite-sample GAE or PPO clipping unbiased.

### Exact transitions and the DPPO surrogate

Require [matched Gaussian transitions](#continuous-diffusion-and-dppo). At every step including the last, use the same clean-estimate clipping, mean μ and positive standard deviation σ in sampling and scoring. For D latent coordinates the conditional log density is `−D log(σ√(2π)) − ||x_{i−1}−μ||²/(2σ²)`. Clipping the clean estimate changes μ. Clamping the resulting draw would introduce boundary mass. The default FlowRL mode has a deterministic last step and approximate scores, so it fails this gate.

For each recorded transition keep the behavior log density ℓ_old frozen. The DPPO ratio is `ρ_i = exp(ℓ_new,i − ℓ_old,i)`. The full chain likelihood ratio is their product. DPPO still clips **each** ratio in its surrogate with the existing denoising discount, advantages and value loss. A category probability ratio, when defined, is a conditional expectation of the full chain ratio over the corresponding behavior region. Neither a single ratio nor the diagnostic mean log score gives this quantity. This adaptation preserves the matched continuous DPPO surrogate. It does not implement categorical PPO, category entropy or an exact marginal-likelihood objective.

### Decoder cases

- **Unordered categories.** For N ≥ 2 use D=N and the index of the largest coordinate. Use the lowest index on ties. For two independent coordinates with conditional means μ₀ and μ₁ and common final σ, the probability of index 1 given the previous latent is Φ((μ₁−μ₀)/(√2 σ)). It depends on a difference of Gaussian draws, with no softmax assumption.
- **Ordinal categories only.** Use D=1 and N−1 fixed strictly increasing finite thresholds. Count thresholds less than or equal to z. Intervals are left-closed at each cut and the first and last extend to infinity. Conditional bin mass is the difference of the Gaussian CDF at its two boundaries. The caller must establish a meaningful order and choose the cuts. There is no task-independent ordering of nominal labels.
- Both rules are total on finite inputs. Under positive Gaussian variance, ties and exact boundaries have probability zero in real arithmetic. Define the tie rules explicitly for float32. Extreme thresholds, small floors or large shifts can still cause poor exploration, roundoff or unstable importance ratios. No grouped actions, learned decoder, clipping of the sampled endpoint or hidden affine conversion.

### Why the other agents remain continuous

For a fixed decoder, the true latent action value is Q(s,g(z)). Within each category region it is constant, with possible jumps at boundaries. A learned smooth critic need not respect those regions. A discrete extension would have to justify its treatment of all latent representatives of a category.

- **DPMD.** In an ideal exponential tilt of a reference density by Q(s,g(z)), integrating over a region multiplies its reference mass by the same exponential factor. That argument alone does not validate the pinned twin critics, noisy reference particles, finite-particle reweighting or temperature update. Particle-weight entropy can count several representatives of one category. A general latent KL also contains a within-category conditional KL. Matching the category tilt alone leaves those terms undetermined.
- **QVPO.** Selecting a best latent and fitting its advantage-weighted epsilon loss distinguishes representatives of one category. A rule for critic invariance and tied winners would need justification. The uniform [0,1) augmentation pushes forward according to region volumes. Symmetric argmax regions can have equal mass, while ordinal bins can have unequal or even zero mass under this proposal. Equal masses still do not turn continuous denoising regularization into discrete entropy. Disabling augmentation alone leaves the critic and selection issues.
- **DACER, QSM and iDEM.** The true decoded Q has zero action gradient almost everywhere and generally lacks one at category boundaries. The pathwise or score-matching updates would require new gradient assumptions. DACER's Gaussian-mixture entropy also has no category-entropy interpretation.
- **SDAC.** Truncated continuous reverse proposals weight regions by their base measure as well as Q. The resulting energy weights and temperature have no general equivalence to a discrete maximum-entropy update.

These are limits of the present derivation. Further adaptations require separate research and owner review. No straight-through or relaxed gradients, new critics or discrete diffusion are justified here.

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
