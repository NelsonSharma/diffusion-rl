# Upstream inspection and selective reuse

## Provenance
- Repository: https://github.com/typoverflow/flow-rl
- Pinned revision audited in planning: bae22f4cad3f9ce0a220aceb877b0e979de89808 (master commit returned by GitHub, committer timestamp 2026-06-08T04:14:46Z).
- Tree/view: https://github.com/typoverflow/flow-rl/tree/bae22f4cad3f9ce0a220aceb877b0e979de89808
- Paper: https://arxiv.org/abs/2603.27450
- License: MIT, copyright (c) 2022 typoverflow. Full exact notice in THIRD_PARTY_NOTICES.md. Check source headers and transitive third-party notices before import. Keep attribution and record the original paths plus modifications.
- The planning audit fetched the tree and actual source files via GitHub. Static inspection only; no installation, code execution, performance test, fork or source files copied into this bootstrap. Recheck files at pinned revision; do not blindly trust cached README or this audit if code disagrees.

## Observed code map (paths relative to upstream root)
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
Independent private repository recommended (owner creates it). Selective extraction, not mandatory FlowRL wholesale dependency: enough shared code to retain structure where useful, remove unrelated agents, environment imports/presets, native extension if not needed, offline datasets, plot/logging/benchmark entrypoints. Could revisit a fork only if owner asks, noting public fork visibility. Preserve license and source provenance; document any modification or reused third-party component at import. No source copied by this bootstrap.
