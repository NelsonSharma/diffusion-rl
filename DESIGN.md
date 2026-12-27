# Core architecture

## Current interface

The [public imports](src/diffusion_rl/__init__.py) include seven continuous-action algorithms and an opt-in [decoded DPPO interface](#decoded-dppo). All support the Phase 3 [network specifications](src/diffusion_rl/networks.py), role injection and explicit capability checks. Sections 1–8 include longer-term design goals.

- Construct `DPMDAgent(obs_dim, act_dim, cfg, seed)` or `DPPOAgent(obs_dim, act_dim, cfg, seed)` with positive vector dimensions, the corresponding frozen config and an integer seed. Use the matching diffusion config. Call `AgentClass.capabilities.check(...)` to check a requested space or model before construction. Both classes require vector observations, continuous actions, epsilon prediction and DDPM. The critic is `twin_scalar_q` for DPMD or `scalar_v` for DPPO. `capabilities.batch_type` and `required_extras` describe data requirements.
- Pass float32 observations `[B,O]` to `sample_actions`. It advances the agent RNG and returns a continuous float32 action `[B,A]` plus metadata. DPMD takes `deterministic=False` for a single draw. Its default ranks stochastic candidates. Evaluation permits one candidate. Training requires `num_particles >= 2`. DPPO draws one chain per observation. `clip_sampler` clips the estimated clean action to `[x_min,x_max]` inside each step. DPMD and DPPO have no final clamp or rescaling.
- `train_step(batch, step)` for DPMD and `train_step(rollout, step)` for DPPO update the agent in place and return scalar metrics. The upstream `step` argument remains for caller compatibility. DPMD uses its internal counter. Call these stateful methods outside JIT. The internal numerical kernels are jitted. Shapes and static settings such as denoising counts can trigger recompilation. Rebuild to change config. See [learner checkpoints](#learner-checkpoints) for restart.
- Supply DPMD `Batch(obs, action, reward, terminal, next_obs)` in float32. Use action coordinates consistent with the critic. Reward and terminal are `[B,1]`. A true termination has terminal 1. For a time limit use 0 and the actual final observation before reset.
- Supply DPPO `RolloutBatch` with float32 observations and next observations `[T,B,O]`, sampled actions `[T,B,A]`, rewards and separate binary terminated and truncated flags `[T,B,1]`. At a time limit, supply the final next observation before reset. Both flags cut the GAE trace. Only termination suppresses the value bootstrap. If both flags are set, termination wins. Both continuous and decoded matched DPPO require a positive normal float32 noise floor.
- Use one unchanged behavior actor per rollout. Keep every sampling metadata field and stack along the leading time dimension, for example `extras = jax.tree.map(lambda *xs: jnp.stack(xs), *step_infos)`. Submit each rollout once. The implementation freezes the saved scores across every minibatch and epoch. Choose a divisor of T times B for complete coverage. FlowRL's shuffle and floor division discard a remainder each epoch.

Call `agent.validate_batch(data)` outside JIT to check a batch without changing model state or consuming keys. Training calls the same checks. A caller may draw and reuse individual off-policy transitions from external replay. `terminal` encodes the complement of the bootstrap mask, so flags for time limits need no extra field. Keep DPPO data ordered until the update computes GAE. Mixing snapshots, replaying stale transitions or shuffling time before GAE invalidates the update. Storage, collection and data selection stay with the caller.

### Additional off-policy agents

Construct `DACERAgent`, `QVPOAgent`, `QSMAgent`, `SDACAgent` or `IDEMAgent` with the same `(obs_dim, act_dim, cfg, seed)` signature. Use the matching keyword-only config, for example `SDACConfig`, with `diffusion=OffPolicyDiffusionConfig(...)`. The [config definitions](src/diffusion_rl/config.py) and [fixtures](tests/online_inputs.py) show all fields. Use the DPMD transition contract and call `validate_batch(batch)` or `train_step(batch, step)` on the host. Updates mutate learner state and return scalar metrics. The caller step is ignored.

Shared settings include positive actor and critic learning rates, optional per-role linear schedules, discount and EMA in [0,1], independent model roles and the [Phase 3 schedule settings](ALGORITHMS.md#schedule-settings). Adam optimizers have independent slots and dropout streams. All five start their internal count at zero. Static choices, array shapes and delayed-update branches can trigger compilation. The caller owns collection and any action conversion.

`sample_actions(obs, deterministic=True)` consumes RNG and returns float32 [B,A] and an empty dictionary for nonempty float32 [B,O]. Both modes are stochastic. Pass a Boolean for `deterministic`. Only DACER clamps the final draw. Others may exceed clean-estimate bounds. For QSM and iDEM the optional exploration noise can also exceed those bounds.

| Config | Critic capability | True | False | Update semantics |
|---|---|---|---|---|
| `DACERConfig` | `twin_gaussian_q` | One draw | Add scaled Gaussian noise before clamping | Two critics, positive actor/alpha periods, entropy fit on host |
| `QVPOConfig` | `twin_scalar_q` | Rank `num_evaluate_samples` | One draw | `num_behavior_samples` ranks target actions for the backup. Train on the best of at least two `num_train_samples` |
| `QSMConfig` | `twin_scalar_q` | Rank `num_samples` | One draw plus Gaussian noise | Match action gradients of mean target Q |
| `SDACConfig` | `scalar_q_ensemble` | Rank `num_samples` | One draw | Minimum over positive `critic_ensemble_size` (default 2) |
| `IDEMConfig` | `twin_scalar_q` | Rank `num_samples` | One draw plus Gaussian noise | Combine minimum target Q gradients over reverse proposals |

Ranking maximizes the minimum online scalar Q across critics. QSM, SDAC and iDEM require positive `temp`. QSM and iDEM use nonnegative `exploration_std` (default 0.1). SDAC requires `num_reverse_samples >= 2`. iDEM permits one or more reverse proposals. SDAC requires a positive-width interval containing zero. iDEM assumes [-1,1]. These proposal bounds apply even when clean-estimate clipping is disabled.

QVPO accepts only `reweight="adv"`. A single training candidate would give identically zero advantages. Positive `clip_grad_norm` applies separately to actor and critic, or use `None`. Negative `entropy_coef` disables augmentation. Otherwise `entropy_num_samples` (default 10) controls the extra rows per observation, including when the coefficient is zero.

DACER requires the `dacer` extra, increasing action bounds, positive `reward_scale`, `initial_alpha` (default 3), `alpha_lr` and nonnegative `noise_scaler`. `target_entropy=None` gives −0.9 times action dimension. The full-covariance mixture uses `entropy_components` (default 3), unsigned 32-bit `entropy_seed` (default 42) and at least two `entropy_num_samples`, at least as many as components. Use enough distinct samples for each state. Collapsed or highly clipped draws may cause scikit-learn convergence warnings. The CPU callback adds synchronization. `update_actor_every` and `update_alpha_every` are independent. Metrics for skipped updates are absent.

### Optimizer settings

Every agent config accepts keyword-only `actor_optimizer` and `critic_optimizer`. DPMD also accepts `temp_optimizer` and DACER accepts `alpha_optimizer`. Each takes a frozen `AdamConfig`. Defaults reproduce the pin's Optax Adam with `b1=0.9`, `b2=0.999`, `eps=1e-8` and `eps_root=0`. Both moment coefficients must be in [0,1), epsilon positive and the inside-root offset nonnegative. DPPO's `max_grad_norm` and QVPO's `clip_grad_norm` retain their existing global-norm clipping before Adam.

| Role | Positive starting rate | Schedule counter |
|---|---|---|
| Actor | DPPO `actor_lr`, otherwise `diffusion.lr` | Actor updates |
| Critic or value | `critic_lr` | Critic or value updates |
| DPMD temperature | `temp_lr` | Temperature updates |
| DACER log alpha | `alpha_lr` | Alpha updates |

Rates stay constant by default. Set both `end_lr` (nonnegative) and `lr_decay_steps` (positive integer) for a linear schedule. `lr_decay_begin` defaults to zero and must be a nonnegative integer. At this update index the rate still equals the initial rate. It reaches the end rate after the specified duration and stays there. Off-policy actors also accept the existing schedule fields on `diffusion`. Supplying both schedules raises an error. DPPO counts minibatch updates. When DACER skips an actor or alpha update, the corresponding counter stays fixed. The external `step` argument never drives a schedule.

### Action coordinates

The optional `action_bounds=ActionBounds(low, high)` on the agent config declares physical bounds for normalized coordinates. Supply two nonempty tuples of length A with finite float32 limits and a positive finite width per coordinate. This option requires `x_min=-1` and `x_max=1`. The config validates and checkpoints the bounds. Conversion runs only when the caller invokes the host methods.

- `bounds.denormalize(z)` maps [-1,1] to [low,high] using the affine rule in section 7. `bounds.normalize(x)` applies the inverse. Both require finite float32 arrays with shape [...,A]. Out-of-range values raise unless the caller supplies `clip=True`, which clips the input before conversion. Expect float32 roundoff.
- Keep the policy, Q inputs and replay in consistent coordinates. When using this mapping, normalize the action actually executed for off-policy replay. Sampler clipping affects clean estimates and does not guarantee that the endpoint is bounded. DACER also clips its final action.
- DPPO stores the original sampled endpoint, chains and scores. Any execution transform belongs outside the learner. The stored scores refer to latent transitions and cannot serve as log densities of clipped physical actions.

### Learner checkpoints

Call `agent.save_checkpoint(path)` between host calls. Use a local file in an existing directory. The writer synchronizes arrays to the host and replaces the destination via a temporary file in the same directory. Allow memory for the serialized state. Resume with the same concrete class using `AgentClass.load_checkpoint(path)`. It returns a fresh learner, rebuilding static Linen and Optax definitions before restoring dynamic state. The saved RNGs determine the next draws. No original seed is required.

Schema 1 stores the FlowRL revision, class, dimensions, complete typed config, model parameters, optimizer slots and steps, schedule counters, agent and dropout RNGs. The six off-policy learners also store their update index and target critics. DPMD and QVPO store their reference or target actor. DPMD saves its temperature model, QVPO both running Q moments and DACER its log-alpha model and running scale. DACER derives target entropy from the restored config and action dimension. DPPO uses the actor step for rollout freshness.

Built-in networks round-trip directly. For custom modules, factories and initializer factories, pass `custom_objects={"encoder-v1": factory}` to **both** methods. At save time each object must be identical to the corresponding config entry. At restore time supply the same implementation and captured settings under the same name. Checkpoints contain identifiers only. The loader checks the schema, pin, class, state structure, array shapes and dtypes. A different implementation with the same shapes can still change results. Load trusted files only and use the same software stack, device type and JAX settings for reproducibility.

Caller-owned data, collection state and external randomness stay outside the file. For DPPO, finish the rollout update before saving or retain its complete original data separately. The [restart tests](tests/test_checkpoint.py) compare an uninterrupted learner with a fresh instance given the same next input. Cross-version migrations, distributed checkpoints and conversion of FlowRL Orbax files are unsupported.

### Model configuration

Use `diffusion_rl.networks.Network(family, hidden_dims, activation, ...)` for registered choices. A hidden width corresponds to one layer or residual block. Available activations are `relu`, `elu`, `mish`, `silu` and `tanh`. `build(output_dim=0)` returns a Linen feature module. Positive output dimensions add the architecture's output projection.

| Family | Widths | Supported options |
|---|---|---|
| `mlp` | Positive widths, empty tuple for identity features or a linear projection | Optional LayerNorm, dropout, kernel and bias initializer factories |
| `residual` | Nonempty, shortcut projection when widths change | Same options and positive integer expansion `multiplier` (default 4) |
| `simba` | Nonempty equal widths | Positive integer `multiplier` (default 4), fixed LayerNorm and initialization |
| `bronet` | Nonempty equal widths | Fixed LayerNorm and initialization |

Use `layer_norm=True` and `0 <= dropout < 1` where supported. `kernel_init` and `bias_init` take zero-argument factories such as `nn.initializers.lecun_normal` and `nn.initializers.zeros_init`. Defaults for MLP and residual layers are orthogonal with scale √2 and zero biases. Activation affects hidden layers. An empty MLP has no hidden activation.

Each role below accepts an unbound Linen module or a zero-argument factory returning one. Roles marked **network** also accept a registered `Network`. Factories run on the host at construction. Use closures for dimensions or other static arguments. A custom module receives float32 vectors as positional inputs and a `training` keyword. Return one float32 array with the same leading axes, including batch, time or candidate axes. Features need positive width. Use differentiable JAX operations that act independently per example. Custom heads must implement the stated mathematical quantity.

| Setting | Inputs → output | Default |
|---|---|---|
| Diffusion `conditioner` **network** | Observation → features | MLP (128, 128) with the predictor activation, Mish for a custom predictor |
| Diffusion `time_embedding` | Time of width 1 → `time_dim` | `"learnable_fourier"`, even width ≥2. Also `"positional"` with even width ≥4 and integer `max_positions` ≥2 (default 10000). Custom widths need only be positive. |
| Diffusion `time_projection` **network** | Embedded time → features | Two Mish layers of width `time_dim` |
| Diffusion `fusion` | Noisy action, projected time, encoded observation → features | Concatenate all three for vector MLPs and custom predictors. Concatenate time and observation for the two conditional predictors. |
| Diffusion `predictor` **network** | Fused features → epsilon of width A. [Conditional predictors](#conditional-vector-denoisers) take the noisy vector and context separately. | MLP using `hidden_dims`, `activation` |
| Agent config `critic_backbone` **network** | Off-policy concatenated observation and action, or DPPO observation → features | MLP using `critic_hidden_dims`, `critic_activation` |
| Agent config `critic_head` **network** | Critic features → one scalar per example, two raw coordinates for DACER | Orthogonal dense linear map with zero bias |

Set both corresponding legacy width and activation fields to `None` for an explicit predictor or critic backbone. The other fields are independent. The library supplies output width A for registered predictors and 1 for scalar heads. DACER requires width 2, split into a mean and a raw scale transformed by softplus. Each returned tensor is [2,...,1]. Custom modules supply their own projections. DPMD maps two critics over separate parameter and dropout keys, giving [2,...,1]. DPPO returns [...,1]. Parameter initialization and tracing check shape and dtype. They cannot certify a user module's semantics or nonzero gradients. See [examples and gradient tests](tests/test_interfaces.py).

Models store trainable parameters and explicit RNGs. Initialization rejects unhandled variable collections such as BatchNorm statistics. Keep module settings static, hashable and compatible with JIT and vmap. Off-policy actor losses and all critic losses run with `training=True` and split the model's dropout stream. Sampling, targets, ranking, advantage estimates and DPPO actor scoring use inference mode. Registered DPPO actor dropout is rejected. Custom DPPO actors must give deterministic outputs for fixed inputs and parameters, including during updates. Never pool over the batch or depend on the minibatch order.

### Conditional vector denoisers

`diffusion_rl.networks.UNet1D` and `Transformer` are frozen, keyword-only specs for the diffusion `predictor` role. Set `hidden_dims=None` and `activation=None` on the diffusion config. Pass the spec itself to the agent. Other roles retain their existing independent settings. A spec's `build()` also returns a standalone Linen module with call signature `(x, context, *, training=False)`.

The noisy action `x` has float32 shape [...,A]. The backbone still embeds and projects diffusion time, then encodes the observation. Their concatenation gives a float32 context [...,C]. An optional custom `fusion(x, time, observation, training=...)` supplies this context instead. The original noisy vector always reaches these two predictors separately. Both return an unbounded float32 epsilon estimate [...,A]. The public actor call and chain metadata stay unchanged.

- Choose a positive `patch_size=P` dividing A (default 1). The adapter groups adjacent action coordinates into L=A/P positions with P channels. It folds all leading axes into independent examples, then restores them after projection. Convolution, attention and normalization never mix examples, particles, rollout steps or denoising steps.
- Both specs support the registered activations (default `"silu"`) and dropout in [0,1) (default 0). Training with nonzero dropout needs a `dropout` RNG. Evaluation is deterministic for fixed inputs and parameters. DPPO rejects nonzero actor dropout. All settings and widths are static. New shapes or settings may require JAX recompilation and new parameters.
- These predictors assume a fixed coordinate ordering. U-Net locality is useful only if the ordering has meaning. With one position there is no spatial downsampling or interaction between distinct action positions. The grouping adds no observation images, action horizons, sequence masks or temporal model.

**UNet1D.** Supply `channels` as a tuple of at least two widths, from full resolution to bottleneck. Each encoder level after the first starts with a stride-two convolution and SAME padding, giving length ceil(L/2). The decoder repeats positions twice, crops the extra rightmost position for odd lengths and concatenates the matching encoder skip along channels. A final per-position dense projection to P channels restores exactly A coordinates.

Each encoder, bottleneck and decoder level uses `blocks_per_level` residual blocks (default 1). Each block applies a convolution, GroupNorm over positions and channel groups, context modulation, activation, dropout and a second convolution. A linear shortcut matches changing widths. `conditioning="film"` applies `(1 + scale) * h + shift` using a learned context projection at each block. `"add"` learns only the shift. All convolutions use `kernel_size` (default 3). Choose positive integer counts. `groups` (default 1) must divide every width, with at least two channels per group so normalization has multiple values even at length one.

**Transformer.** Supply positive integers `depth`, `model_dim`, `num_heads` and `ffn_dim`. The model width must be at least two and divisible by the head count. Each action patch is projected to model width. A separately projected context enters as one prefix token (`conditioning="token"`, default) or is added to each action embedding (`"add"`). `position="learned"` uses a trainable table. `"sinusoidal"` uses fixed sine and cosine pairs with base 10000. These positions are distinct from diffusion time.

Each block uses pre-LayerNorm, bidirectional multi-head self-attention and a two-layer feed-forward network with the configured hidden width and activation. Dropout acts on both residual updates. Attention memory grows quadratically with token count. The output discards the context token when present, applies LayerNorm and projects each action token to P coordinates.

Both specs round-trip through [schema 1](#learner-checkpoints) without a custom registry. A checkpoint with either new type requires a reader that knows that type. Older configurations retain their fields and parameter paths.

### DPPO rollout metadata

K is the number of denoising steps. A single sampling call returns the shapes below without the leading T axis.

| Key | Shape and dtype | Contract |
|---|---|---|
| `action_chains` | [T,B,K+1,A] float32 | Initial Gaussian noise through final sampled action, in generation order |
| `behavior_scores` | [T,B,K] float32 | One frozen score for each consecutive pair. Its meaning depends on [transition mode](ALGORITHMS.md#continuous-diffusion-and-dppo). |
| `policy_step` | [T,B,1] int32 | Actor optimizer step at collection, checked against the current agent |
| `matched_gaussian` | [T,B,1] bool | True only for matched sampling, checked against the actor |
| `log_prob` | [T,B,1] float32 | Optional diagnostic mean over K scores, unused in updates |

Phase 1 chain-only batches must be recollected. Host checks reject missing fields, stale or mixed steps, mode mismatches, nonfinite scores, nonbinary flags and actions differing from the chain endpoint. These checks synchronize with the device. The caller remains responsible for actor identity. Two learners at the same optimizer step can have different weights. Do not combine learners or modify parameters manually during collection. If an application transforms actions, preserve the original chain and endpoint for DPPO.

### Decoded DPPO

`DecodedDPPOAgent(obs_dim, act_dim, cfg, seed)` adds a deterministic execution map to the matched DPPO sampler. Use `DecodedDPPOConfig` with the same fields as `DPPOConfig` plus a required keyword-only `decoder`. Request the execution capability explicitly with `DecodedDPPOAgent.capabilities.check(action_type="discrete", critic="scalar_v")`. The ordinary agent classes continue to require continuous actions. The scalar V depends only on observations.

| Decoder | Required latent width D | Zero-based execution |
|---|---|---|
| `ArgmaxDecoder(num_categories=N)` | N ≥ 2 | Index of the largest coordinate. The smallest index wins a tie. |
| `OrdinalBins(thresholds=(-.5, .5))` | 1 | Number of cuts ≤ the sample. Use only for ordered ranks. The outer intervals are unbounded. |

Set `act_dim=decoder.latent_dim`. `decoder.num_categories` counts the possible labels. Ordinal thresholds must form a nonempty tuple of finite values strictly increasing after float32 conversion. The caller defines and preserves the category ordering. Both host-side `decode(z)` methods require finite float32 [...,D] and return int32 [...,1]. Keep the decoder and policy fixed throughout collection. Custom, stochastic, grouped, masked and hybrid decoding are unsupported.

Use `transition_mode="matched_gaussian"` and a positive normal float32 standard deviation floor. Keep `action_bounds=None`. The optional `clip_sampler` still applies only to the clean estimate. The decoder sees the entire unmodified endpoint. Host sampling, validation and training stay outside JIT. Model and optimizer settings retain the continuous DPPO restrictions.

1. Call `latent, extras = agent.sample_actions(obs)` once per step. Sampling consumes exactly the continuous actor's RNG stream. Decoding uses no random draw. Execute the category in `extras["executed_actions"]` of shape [B,1].
2. Stack the float32 latent endpoints in `RolloutBatch.actions` [T,B,D]. Stack the original [DPPO metadata](#dppo-rollout-metadata) with A=D, plus int32 `executed_actions` [T,B,1]. Collect rewards, successor observations and both flags from those executions. Preserve the final pre-reset observation for timeouts. Never substitute a category for a latent or infer the latent from a label.
3. Submit one fresh rollout to `train_step(rollout, step)`. The host checks the usual policy step, mode, frozen-score format and endpoint agreement. It also rejects nonfinite chains and requires exact equality between every execution record and the decoded endpoint. The numerical update consumes the recorded chain, behavior scores and outcomes. It never differentiates through execution.
4. Use `save_checkpoint` and `DecodedDPPOAgent.load_checkpoint` for learner resume. Schema 1 records the decoder type and settings. The continuous DPPO checkpoint type is separate. Caller-owned rollouts must be saved independently.

The library cannot verify external execution, reward attribution, ordering semantics or actor identity from metadata alone. Two actors at the same step can differ. Discard affected rollouts if a category is remapped or overridden, the decoder changes or the policy changes during collection. See the [mathematical scope](ALGORITHMS.md#phase-7-derivation-for-decoded-dppo).

## 1. Dependency boundary

Downstream application -> public library -> algorithms/model contracts/diffusion/utility primitives -> JAX ecosystem.

The reverse dependency is prohibited. The core accepts observations and training batches, computes actions and updates, and returns state/metrics. It does not instantiate, reset or step an environment; collect episodes; determine total training duration; select task rewards; choose benchmark seeds; evaluate policies; run sweeps; plot or send logs to experiment services. An app is free to use any simulator, environment adapter, replay source or training policy compatible with the contracts.

No mandatory Gymnasium or simulator dependency. A neutral action/observation specification is preferable. Optional external interoperability belongs outside the mandatory core and is deferred unless requested. Generic pure numerical GAE, replay/rollout storage, normalizers, Bellman targets and return diagnostics are legitimate reusable components. The library may schedule updates intrinsic to an algorithm (actor/critic delay, target updates, optimizer schedule) from a supplied update counter; no environment-specific training schedule. Baselines belong to independent downstream projects.

## 2. Proposed logical package structure

Working import name: diffusion_rl (owner can rename). Actual folders may differ if a simpler extraction preserves source parity.

| Module | Responsibility |
|---|---|
| algorithms | DPMD, DPPO, DACER, QVPO, QSM, SDAC, iDEM and their typed algorithm states |
| diffusion | Continuous noising, schedules, reverse samplers, parameterization, transition probability helpers |
| networks | MLP, residual MLP, Simba, BroNet, conditional 1D U-Net and transformer, factories and compatible custom modules |
| models | Role-specific denoiser/conditioner, time embedding, critic/value heads, state/optimizer wrappers |
| actions | Explicit continuous mappings and the two deterministic execution maps for decoded DPPO |
| config | Typed validated algorithm, diffusion, model, optimizer and action configurations |
| data | Off-policy and on-policy batch contracts, generic replay and rollout storage, optional normalization |
| functional | Shared numerical operations, losses, GAE, minibatches, target updates, schedules |
| serialization | Complete learner-state and configuration checkpoints, version metadata |
| tests | Core unit and synthetic integration tests only, outside installed package if cleanest |

No benchmark-specific code or presets in repository initial implementation; no conventional baseline code. Source names/layout can be retained if they already fit. Do not create empty modules just to imitate the table.

## 3. Conceptual public interface (not a committed API)

- Initialize from observation/action specifications, algorithm configuration, injected model factories or registered architectures, and RNG/seed. No environment object is required.
- Sample from observations; return continuous actions and algorithm-specific sampling metadata (e.g. DPPO chain), plus explicit updated RNG/state where appropriate. Do not equate best-of-N evaluation with truly deterministic sampling.
- Update from supplied transition minibatches (off-policy) or rollout batches (on-policy), and an explicit or internally maintained update counter. Return updated state and numerical metrics. No recording or side-effecting logging required.
- Serialize/restore state and config. Include full learner state and any necessary module definitions or stable reconstructible identifiers; custom user modules may need user-provided reconstruction.
- Declare capabilities: supported action type, observation shape, allowed output parameterization/sampler, required batch fields, critic roles and gradient requirements. Invalid combination errors should explain why.
- Preserve upstream agent facade initially if efficient, but expose clear documented state and reproducible functional internals. JAX keys must be split/consumed correctly; JIT static options and expected recompilation must be documented.

## 4. Data contracts

First version: single-agent, fixed-dimensional numerical vector observations, bounded continuous vector actions; arbitrary batch sizes within compiled shape constraints. Preserve observation/action dtype and shape deliberately (float32 default for numerical models). Structured/image observations, sequence actions, multi-agent and hybrid spaces are future work, not implied by offering a transformer or U-Net.

Off-policy transitions: observations, executed normalized continuous actions in the same coordinates as the critic and policy, rewards, next observations, terminated and truncated flags (or an explicit validated bootstrap mask), optional metadata required by a specific method. Document one-step bootstrapping and time-limit handling; terminal and truncation should not be conflated. Allow external batches without forcing the provided buffer.

On-policy rollouts: ordered time and batch axes, actions, rewards, observations, next observations, terminated, truncated, policy provenance and per-method extras. DPPO requires sampled denoising chains and behavior-policy transition likelihoods or an immutable behavior snapshot permitting recomputation. Preserve collection-time identity, avoid using an already updated actor for old likelihoods. GAE and bootstrap must use correct final observations. Rollout dimensional values can be derived from actual input instead of hardcoding environment count, while static compile settings may still be required.

[Decoded DPPO](#decoded-dppo) stores the original continuous sample and executed category separately. The other algorithms retain continuous action data.

## 5. Network architecture and role contracts

The mathematical role is independent of neural architecture. Use Flax Linen compatible modules with documented call shapes and JAX differentiability. For continuous DDPM epsilon prediction, denoiser receives noisy action x_t, diffusion time t, and observation condition s; output has the same action shape, and represents epsilon. A custom noise predictor may require explicit conditioning and shape adapters. Do not treat prediction of x0 or score as interchangeable without mathematically valid conversion and tests.

- Separate choices for observation encoder, time embedding, conditioning mechanism, denoising backbone, Q backbone, V backbone, and critic heads; no shared backbone-class switch required.
- Preserve vectorized leading axes (candidates, particles, ensembles, batches, timesteps) as required. Test vmapped and jitted behavior.
- Role-specific critic outputs remain mandatory: scalar Q, scalar V, ensemble, or Gaussian return mean/positive std; changing backbone does not permit changing loss semantics. Differentiable action inputs required when the method uses action gradients.
- Explicit support for training vs inference, initialization, RNG/dropout, optimizer state and optional mutable Flax collections only if implemented. Reject unsupported module features instead of silently discarding state. Network module injection/factory can coexist with string-configured registered components.
- Reuse MLP, ResidualMLP, Simba and BroNet (if compatible); expose independent widths, depths, activations, normalization, dropout, initialization, expansion factor as implemented. Simba requires consistent hidden widths in the upstream version.
- Expose condition encoder widths independently (upstream often hardcodes [128,128]); Fourier/sinusoidal embedding types and dimensions.
- [Optional conditional vector denoisers](#conditional-vector-denoisers) include a 1D U-Net and a transformer, with explicit shape adaptation/conditioning and output projection back to epsilon. U-Net channels, down/up blocks, kernel size, groups, etc.; transformer depth, model dimension, heads, FFN size, positional/time/observation conditioning. These are not upstream features and must be tested before claims of support. They are optional, not required for vector observations or first algorithm parity.
- User-defined compatible Flax modules must be usable without editing algorithm source; independently configure optimizers/learning rates for roles where relevant.

## 6. Configuration

Typed configs and validation; configs may be Python dataclasses or another minimal typed mechanism. No Hydra/CLI required in core. A serialized config must identify algorithm, model specs and critical state options. Defaults reproduce upstream where meaningful, not a task preset. Fully expose *implemented* knobs; not all combinations are valid.

Shared groups:
- Action/observation spec: dimensions, data layout/dtype, bounds, normalization/codec choice; no task IDs.
- Diffusion: time/prediction parameterization, schedule and its coefficients/time limits, timestep grid, denoising steps, sampler/solver, sampling variance and intermediate clipping/bounds where supported. Distinguish continuous-time diffusion grid from discrete number of reverse steps. Do not promise independent training/inference step counts if an algorithm ties them.
- Networks: per-role registry identifiers or factory injection; dimensions, depth, activation, normalization, embeddings, conditioning, critic ensemble size and role-specific output type where supported.
- Optimizer: learning rate/schedule, optimizer type when supported, gradient clipping, target update coefficient/interval, discount, update frequency, dtype, RNG seed.
- Algorithm-specific knobs: ALGORITHMS.md. Distinguish algorithm math from external collector budget, evaluation frequency, random warmup policy or number of experiment seeds (not core config).
- Make ranges and conflicts explicit (positive steps, valid bounds, optimizer/schedule types, supported prediction, stochastic transition likelihood compatibility). Static JAX config may trigger recompilation.

## 7. Continuous action transformation

Neutral bounded continuous action specification. A simple optional affine rescaling from normalized actor domain to executable range is typically appropriate: a = low + (z+1)*(high-low)/2 for z in [-1,1]. Keep coordinates consistent across policy, critic, replay, and sampled targets. Any clipping/squashing must preserve requirements of the original method and be visible in the API; never silently add an action transform inside a loss or change likelihood semantics. Arbitrary unbounded spaces need explicit validation.

## 8. Checkpoint and tests

Checkpoint includes params, optimizer slots, target/reference models, entropy/temperature coefficient, RNG keys, running statistics and update counters, algorithm/config schema and upstream provenance when needed. Reconstruct architecture deterministically; compare next update/sample under identical RNG after save/restore. Do not claim full resume from model-only checkpoints.

Use unit tests, CPU integration smoke updates with synthetic data, source-parity checks (same initial params/inputs/keys when feasible), gradient checks, deterministic replay with RNG, shape/config errors and package import without simulator libs. Record verified results. No empirical benchmark campaign in core.
