# Upstream inspection and selective reuse

## Provenance
- Repository: https://github.com/typoverflow/flow-rl
- Pinned revision audited in planning: bae22f4cad3f9ce0a220aceb877b0e979de89808 (master commit returned by GitHub, committer timestamp 2026-06-08T04:14:46Z).
- Tree/view: https://github.com/typoverflow/flow-rl/tree/bae22f4cad3f9ce0a220aceb877b0e979de89808
- Paper: https://arxiv.org/abs/2603.27450
- License: MIT, copyright (c) 2022 typoverflow. Full exact notice in THIRD_PARTY_NOTICES.md. Check source headers and transitive third-party notices before import. Keep attribution and record the original paths plus modifications.
- Phase 1 fetched the exact commit by SHA over Git HTTPS, checked out detached HEAD, verified a clean checkout and ran `git fsck --full`. The root tree is `6624db395c50dd32a0d121029b8ddf6ae7fc307d` (242 tracked files). The committer time matches the pin. The upstream package identifies itself as 0.2.0.

## Phase 1 source manifest

Paths below are relative to the pinned repository. Each SHA is a Git blob ID from `git ls-tree -r HEAD` in that checkout. Local Python paths are relative to `src/diffusion_rl/`. The import paths, type hints, validation, comments and module boundaries have been adapted for this package.

| Upstream path | Blob SHA | Local use |
|---|---|---|
| `LICENSE` | `65bd038fb88cb993019258ffb6013b0bbbd7443d` | THIRD_PARTY_NOTICES.md, exact MIT block |
| `setup.py` | `8ff8c6e034db64ded191a3c87abff8b23dbe0adc` | Dependency audit only |
| `pyproject.toml` | `7228827dc9e47c4e18f29f8a5bbc532e3b3a2792` | Build audit only |
| `flowrl/agent/base.py` | `74e25dbd309a4f2462e92f4f18d920fe130298c6` | _base.py, dimensions, config and seed |
| `flowrl/agent/online/dpmd.py` | `9485263a7f06b1d3d7fc4c4d4ecf381cf6d4b10c` | dpmd.py, DPMD agent and update |
| `flowrl/agent/online/dppo.py` | `8f299f0f8ccf6eddc987665ccd8bfeffa10f4d6a` | dppo.py, chain scores, agent and update |
| `flowrl/agent/online/ppo.py` | `e1fdc1af3cc0f757dc1d8d446bfa4056fabc567e` | _functional.py, compute_gae, normalize_advantages, clipped_value_loss, make_minibatch_indices |
| `flowrl/config/online/algo/dpmd.py` | `4700a0ca1837b8bfcae5273efa06bbc06f3a2649` | config.py, DPMD fields |
| `flowrl/config/online/algo/dppo.py` | `97aa5cc437cab066d81fb8ec93b46156388cff76` | config.py, DPPO fields |
| `flowrl/flow/continuous_ddpm.py` | `7bf4b311d2f1f43a851c67aa9b36d847792bc61a` | _diffusion.py, schedules, forward noise and DDPM scan |
| `flowrl/flow/ddpm.py` | `715f8770dce2d47e93cde746137fbe162a9fdb99` | _networks.py, DDPMBackbone only |
| `flowrl/functional/activation.py` | `b1ebd42c67bbb6cd7e67b32e19cb4b3b74672ac6` | _networks.py, activation lookup and mish |
| `flowrl/functional/ema.py` | `f438ff4e04e4e5f21ff18151822e310c8cc132af` | _model.py, ema_update |
| `flowrl/module/critic.py` | `913ffe299f001f824352fe344ee439a1ed188659` | _networks.py, Ensemblize and ScalarCritic |
| `flowrl/module/initialization.py` | `ddca408ea13ef2f589a3d91a8d0c178c35e102f0` | _networks.py, orthogonal and zero defaults |
| `flowrl/module/misc.py` | `86c856b023672aa1d82cce0053d56faf47c6a2d2` | _networks.py, positive coefficient with fixed initialization |
| `flowrl/module/mlp.py` | `f447c358f005c555ea3bdd5d88b7571bb86e2c38` | _networks.py, MLP only |
| `flowrl/module/model.py` | `a4f4c89cc3ba912f7942624c277ca317d0506e14` | _model.py, Model and empty optimizer |
| `flowrl/module/time_embedding.py` | `fb89df8c752b5eaa62b5b2d9a0c6e81a43cc1dd7` | _networks.py, LearnableFourierEmbedding |
| `flowrl/types.py` | `0af6d9c6f1b983379d06da17a9c4e9d9a5a98942` | types.py, batch dataclasses and array types |

The MIT block in THIRD_PARTY_NOTICES.md matched the upstream LICENSE byte for byte. The tree contains one license file. Inspection of the selected source and headers found no additional notices. The upstream README acknowledges Jax-CORL and DAC as inspiration. Neither the separately attributed DreamerV3 math in `functional/math.py` nor the FastTD3 environment wrapper was copied.

### Extraction boundary

- The new package initializer imports the two agents, their configuration classes and the two batches. The upstream online initializer imports other agents eagerly. Its config registry pulls in Hydra, task configuration and other algorithms. The shared base imports an offline config and Orbax. None of those import paths are retained.
- Both agents use the host initializer, typed configs, JAX pytrees, Flax TrainState, Adam, MLP denoiser, learnable Fourier embedding, two-layer time and observation encoders, scalar head and continuous DDPM. The sampler keeps the original RNG splits, clipped or unclipped clean-action estimate, history, grid exponent 1 and schedule constants. Only the inference branch used by these agents is included. Other solvers, their scan state, standalone diffusion training and unused schedule overrides are omitted.
- DPMD also needs the vmapped twin Q head, positive temperature and EMA. The optional actor LR decay remains. The critic call omits a keyword that Flax vmap ignored and the scalar head never used. The squared-error cap uses JAX's current `max` keyword with the same value 3.0. One approved output fix removes the extra slice for best-of-one selection, which previously returned just coordinate zero. No ranking, draws or loss changed.
- DPPO uses exactly four helpers from `ppo.py`. The conventional agent, actor, adaptive LR and surrogate loss do not enter the package. Rollout axes supply the dimensions formerly duplicated in config. Minibatch size remains floor division and the shuffled remainder is dropped. The disabled clip schedule and its two inputs are omitted.
- The facades omit registry names, architecture and solver switches, ignored sampling arguments and model-only save/load. DPMD uses its configured candidate count. DPPO always draws one chain. External batches replace all buffers. DPMD drops the unused `next_action` field. The upstream callers in `examples/online/main_mujoco_offpolicy.py`, `examples/online/main_isaaclab_onpolicy.py` and `flowrl/dataset/buffer/state.py` were consulted for shapes, terminal flags and extras only.
- The package imports only the standard library, JAX, Flax and Optax directly. The CPU constraints record the tested runtime and test dependency closure. NumPy is transitive and used directly in tests. Flax brings in Orbax even without a checkpoint API. JAX, jaxlib, Flax, Optax and Orbax ship under Apache 2.0, NumPy under BSD terms with bundled notices, pytest under MIT. Their code is installed separately. No simulator, CUDA plugin, pybind11 build, Distrax, scikit-learn, tracker, plotting or runner dependency is required.

The remaining sections describe the upstream planning audit. Only the manifest above identifies code included here.

## Upstream code map (paths relative to upstream root)
| Path | Reuse / concern |
|---|---|
| flowrl/agent/base.py | BaseAgent(obs_dim, act_dim, cfg, seed), train_step, sample_actions, Orbax checkpoint support. Currently imports offline BaseAlgoConfig; replace with neutral shared config. |
| flowrl/agent/online/{dpmd,dppo,dacer,qvpo,qsm,sdac,idem}.py | Carry over actor/critic update functions and facades subject to source verification; retain math and valid config. |
| flowrl/agent/online/ppo.py | DPPO imports clipped_value_loss, compute_gae, make_minibatch_indices, normalize_advantages. Extract attributed generic helpers only; remove PPO agent. |
| flowrl/agent/online/__init__.py and other __init__.py files | Existing eager imports include unrelated algorithms (SAC, TD3, TD7, PPO, CtrlSR, DiffSR, flow methods, etc.); restrict exports to selected agents. |
| flowrl/flow/continuous_ddpm.py | Primary continuous actor used by audited agents. Takes injected network through create; samples Gaussian-noised continuous actions. Linear/cosine alpha/sigma schedules, quadratic time grid, DDPM/DDIM/DPM2/DPM++2M solvers, sample history. Expose valid parameters; maintain solver requirements. |
| flowrl/flow/ddpm.py | DDPMBackbone (alias ContinuousDDPMBackbone), condition and time embeddings, concatenates x, time, condition; reuse needed primitives, audit discrete-time continuous-action DDPM support as needed (not discrete action diffusion). |
| flowrl/module/model.py | Flax TrainState, injected network.init/apply, Optax, explicit dropout RNG, gradient update; review mutable-state support and checkpoint semantics. |
| flowrl/module/mlp.py | MLP, ResidualMLP, ResidualLinear. Hidden dims, activation, normalization, dropout, init. |
| flowrl/module/simba.py | Simba/SimbaBlock, equal hidden dimensions, layer norm and residual expansion. |
| flowrl/module/bronet.py | BroNet present; verify compatibility before offer. |
| flowrl/module/time_embedding.py and initialization.py | Fourier embedding and init primitives; expose choices. |
| flowrl/module/critic.py | ScalarCritic, GaussianCritic, CategoricalCritic, Ensemblize, time-dependent and legacy MLP critics. Preserve role semantics; categorical value head does NOT mean discrete actions. |
| flowrl/module/actor.py | Conventional deterministic and Gaussian actor classes; exclude unless generic helper required, not exposed standalone. |
| flowrl/module/misc.py; flowrl/functional/* | Tunable coefficients, activations, EMA and math utilities as referenced by selected algorithms. |
| flowrl/config/online/algo/*.py | Algorithm config dataclasses; extract selected ones and common definitions, expose supported knobs, validate and remove inert fields. |
| flowrl/types.py | Batch and RolloutBatch pytree containers. Batch has obs, action, reward, terminal, next_obs, next_action; RolloutBatch has terminated/truncated and extras. Refactor generic contracts carefully. |
| flowrl/dataset/buffer/state.py | NumPy replay buffer and normalizers; actions float32 (capacity, action_dim), single done field. Optional prioritized LAP buffer uses native data_structure extension. Prefer minimal plain buffer or external batches; isolate extension unless genuinely required. |
| flowrl/env/*; examples/*; scripts/*; config/* task-specific | Do not copy into core; inspect only for semantics. |
| setup.py / pyproject.toml | Do not copy mandatory install requirements wholesale. Derive minimal dependency closure. |

Other upstream online agents include GeMPO, GenPO, FPOPP, DriftPO, NCLQL, CtrlSR and DiffSR. They are outside initial scope; inspect dependencies rather than importing wholesale. DIPO/DIME not found in the pinned agent tree as standalone implementations.

## Action spaces and environment interfaces (verified static findings)

- BaseAgent takes integer observation/action dimensions, not a discrete specification. Noise samples and replay action storage are floating-point vectors. Algorithm candidates are continuous and argmax(Q across candidates) selects an entire continuous action vector.
- No native discrete-to-continuous category encoding, continuous-to-discrete decoding, MultiDiscrete/MultiBinary or hybrid-action handling was identified in audited algorithm/entry-point source. Do not confuse CategoricalCritic with discrete actions, or diffusion over discrete time with diffusion of discrete-valued actions.
- examples/online/main_mujoco_offpolicy.py uses Gymnasium gym.make, RescaleAction and continuous space shape[-1]. DMC and HumanoidBench runners likewise assume vector dimensions, sample continuous actions and environment steps outside algorithm.
- flowrl/env/online/dmc_env.py exposes Gym Box action space, with optional pixel observations; audited agents generally initialize vector observation networks, so pixel support is not universal.
- humanoidbench_env.py wraps Gym and casts action to float32. isaaclab_env.py wraps continuous tensor action sizes and converts NumPy floats into Torch for environment stepping. On-policy IsaacLab runner collects chains outside algorithm.
- examples include DMC, MuJoCo, HumanoidBench, IsaacLab, D4RL offline and toy2d. These are not package scope or planned benchmarking milestones.
- examples/online/config/mujoco/algo/dpmd_classification.yaml exists but is not evidence of discrete action support: it describes continuous diffusion bounds and a weighting option, no decoder.
- Future apps can define any compatible environment through neutral specs and external data collection. See DESIGN.md.

## Current architecture limitations (audit)
All seven selected algorithms use ContinuousDDPM with ContinuousDDPMBackbone aliasing DDPMBackbone; injected noise predictor, condition/time embeddings; output continuous epsilon. Most selected constructors map cfg.backbone_cls to MLP or Simba and use that choice for both actor and critic. They use LearnableFourierEmbedding and condition MLP hardcoded (128,128); several configs include nested backbone_cls but constructors use the top-level choice. Network definitions and math are not fully separated. A change to denoiser architecture must preserve condition/time encoding and critic output contract, not alter objective. No U-Net or transformer in inspected core module listing.

Preserve:
- DPMD and QVPO scalar Q ensembles and separate reference/target actor behavior.
- DPPO scalar STATE value critic and reverse transition probabilities, candidate count = 1.
- DACER Gaussian critic mean/std; scikit-learn GaussianMixture called through jax.pure_callback for entropy estimate.
- QSM/iDEM gradients of critic with respect to action, SDAC scalar Q reverse sample weighting.

## Review list before making correctness claims
These are static observations, not confirmed bugs. Validate against source and papers, preserve upstream parity where intended; any correction receives its own rationale/test.
- Several constructors hardcode cosine, noise_schedule_params={} and time-grid exponent; DPPO exposes noise_schedule. Some solver settings are not forwarded to all call paths. Audit every exposed field for actual effect; do not silently activate unused options as if paper-faithful.
- DPPO: imports shared math from PPO. train_step currently calculates minibatch size from cfg.num_envs * rollout_length; can derive from actual shape subject to JIT constraints. It computes old log probabilities at start of update from current actor and recorded chains (requires behavior actor unchanged until update). It has finite std and clipped log probabilities although DDPM final reverse transition lacks injected noise and sampler may clip estimated x0; review likelihood consistency, clipping and deterministic final step against original DPPO. The clip_epsilon_base/rate schedule calculation is commented out in upstream (constant clip_epsilon currently applied); don't advertise unsupported fields. Do not change silently.
- DPMD/QVPO best-of-N evaluation can remain stochastic; document sampling semantics rather than promise deterministic evaluation.
- Audit DACER Gaussian critic selection/aggregation, configured ensemble size vs assumptions of twin critics, entropy estimation target, clipping and noise scaling.
- Model.create uses only params from network.init and state.apply_fn; mutable collections such as batch_stats may not be handled. Start with compatible stateless modules or explicitly implement/test stateful collections later.
- BaseAgent.save stores selected models' TrainStates; other runtime counters, RNG, dropout RNG, coefficients/running stats may not be included; inspect DACER log_alpha, running stats, QVPO stats, DPMD counter, etc. Test complete restart, not simply weight reload.
- ReplayBuffer uses done/terminal single field; preserve explicit termination/truncation semantics or validated bootstrap mask. Global np.random used by buffer; expose reproducibility without implicit environment coupling.
- Source tests/installation not run during planning. Do not represent parity or performance as confirmed. Version-pin before changes.

## Dependency starting point
Pinned setup.py lists Python >=3.11, jax[cuda12]==0.5.3, flax==0.10.5, orbax-checkpoint==0.11.23, gymnasium, shimmy, Cython<3, six, tqdm, Hydra, distrax, tensorboardX, scikit-learn==1.6.1, wandb, matplotlib, imageio[ffmpeg]; simulator extras and pybind11 native extension. Optax is imported in actual code; declare as direct dependency when used. These are upstream details, not a final dependency lock. Use minimal JAX/Flax/Optax/NumPy stack, Orbax for checkpoint if needed, Distrax where actual code requires, scikit-learn for DACER, Pytest for development. CPU install without CUDA wheel and without simulators/logging stack; optional accelerator install appropriate to machine. Verify versions and licenses rather than arbitrarily upgrading everything.

## Reuse decision
Phase 1 uses a selective extraction. FlowRL itself is neither an installation requirement nor a runtime import. Future imports require their own provenance and notice checks.
