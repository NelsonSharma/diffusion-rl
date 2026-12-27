# Diffusion RL

A standalone Python/JAX library for online reinforcement learning with **continuous diffusion policies**. The library provides algorithms and reusable mathematical, neural-network and state/data components. Applications own environments, collection loops, experiment budgets, evaluation and benchmarking.

**Ready for external environment testing.** DPMD, DACER, QVPO, QSM, SDAC and iDEM use off-policy batches. DPPO uses fresh on-policy rollouts. All seven support continuous vector actions. [Decoded DPPO](#decoded-dppo) also supports execution of a single category. See [CPU verification](ROADMAP.md#stabilization-verification) and [integration contracts](DESIGN.md#current-interface).

**Pre-release corrections.** [DACER](ALGORITHMS.md#dacer) now pairs target samples per transition. DPMD uses stable particle weights. Set `num_particles >= 2` for DPMD and `num_reverse_samples >= 2` for SDAC. Matched DPPO requires a positive normal float32 standard deviation floor. QSM and iDEM use separate exploration keys, changing fixed-seed behavior streams. See the [comparison record](UPSTREAM.md#stabilization-comparisons) before comparing runs across versions.

**FlowRL behavior.** QVPO uses one action draw for collection. `num_behavior_samples` controls the critic backup. Use a negative `entropy_coef` to disable uniform augmentation. Zero still includes zero-weight rows. DACER retains FlowRL’s shared running scale and update schedules. See [method contracts](ALGORITHMS.md#phase-4-update-contracts).

**DPPO migration.** Collect fresh rollouts and stack the metadata returned by `sample_actions`. Chain-only batches from Phase 1 lack the required per-step behavior scores. Supply the final pre-reset observation at time limits. The default `transition_mode="flowrl"` preserves the upstream sampling and approximate scoring rules. Set `transition_mode="matched_gaussian"` in `DPPODiffusionConfig` for stochastic transitions with matching joint Gaussian log densities, including the last step. See [transition laws and limitations](ALGORITHMS.md#continuous-diffusion-and-dppo).

## CPU installation and checks

Run these commands from the repository root. The constraints capture the tested Linux x86-64 CPU versions. To work on the library and use all seven agents in the same Python 3.11 environment, install in editable mode.

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install -c constraints-cpu.txt -e '.[dacer]'
.venv/bin/python -m pip check
```

Use `-e .` if you do not need DACER. Run your application with the same interpreter. For the synthetic test suite, add the test extra and run

```sh
.venv/bin/python -m pip install -c constraints-cpu.txt -e '.[test]'
.venv/bin/python -m pip check
.venv/bin/python -m pytest -q -W error
```

[Test settings](tests/conftest.py) and [smoke examples](tests/test_smoke.py) show DPMD and DPPO. [Off-policy configurations](tests/online_inputs.py) and [replays](tests/test_online.py) show the five additional constructors, synthetic inputs and checks. The small configurations are test fixtures. See [DESIGN.md](DESIGN.md#current-interface) for sampling, state and rollout requirements.

For optional NVIDIA GPU use, first check the driver and platform requirements in the [JAX installation guide](https://docs.jax.dev/en/latest/installation.html). In a separate compatible environment, install the package with `python -m pip install . 'jax[cuda12]==0.5.3'`. Check `jax.devices()` before training. The constraints above cover CPU only. Accelerator installation, execution and restart equivalence remain untested.

## Off-policy example

```python
import jax.numpy as jnp
from diffusion_rl import OffPolicyDiffusionConfig, QSMAgent, QSMConfig

actor = OffPolicyDiffusionConfig(
    hidden_dims=(32, 32), activation="mish", time_dim=8, steps=4,
    clip_sampler=True, x_min=-1., x_max=1., lr=.001,
)
cfg = QSMConfig(
    critic_hidden_dims=(32, 32), critic_activation="elu", critic_lr=.001,
    diffusion=actor, discount=.99, ema=.01, temp=1., num_samples=4,
)
agent = QSMAgent(obs_dim=4, act_dim=2, cfg=cfg, seed=0)
actions, metadata = agent.sample_actions(jnp.zeros((3, 4), dtype=jnp.float32))
```

### Connect your environment

Keep collection in your application. For a single environment, add a batch axis to the float32 observation before sampling. For the QSM example above, the following function maps normalized actions to physical bounds and returns the action to store in replay. Set the bounds to match your environment.

```python
from diffusion_rl import ActionBounds, Batch

bounds = ActionBounds(low=(-2., 0.), high=(2., 10.))

def collect_action(observation):
    obs = jnp.asarray(observation, dtype=jnp.float32).reshape(1, 4)
    raw, _ = agent.sample_actions(obs, deterministic=False)
    executed = bounds.denormalize(raw, clip=True)
    return executed[0], bounds.normalize(executed)[0]
```

Execute the first return value and store the second in replay. If your application modifies the action again, normalize the actual executed action for replay. For a timeout, retain the final observation before reset. With float32 arrays sampled from replay, one update is

```python
def update(obs, actions, rewards, terminated, next_obs, step):
    batch = Batch(obs=obs, action=actions, reward=rewards.reshape(-1, 1),
                  terminal=terminated.reshape(-1, 1), next_obs=next_obs)
    return agent.train_step(batch, step=step)
```

Use shapes `[B,4]` for both observations and `[B,2]` for actions in this example. Only true termination sets `terminal=1`. For DPPO keep the raw latent actions and sampling metadata, and submit one fresh ordered [RolloutBatch](DESIGN.md#dppo-rollout-metadata) per update. See [off-policy settings](DESIGN.md#additional-off-policy-agents) for all six off-policy agents.

## Action conversion and restart

Continuing from the QSM example, use one lower and upper limit per action coordinate and configure the critic's learning-rate schedule independently. Rebuilding with a new config initializes a fresh agent.

```python
from dataclasses import replace
from diffusion_rl import ActionBounds, AdamConfig

bounds = ActionBounds(low=(-2., 0.), high=(2., 10.))
cfg = replace(cfg, action_bounds=bounds,
              critic_optimizer=AdamConfig(end_lr=.0001, lr_decay_steps=500))
agent = QSMAgent(4, 2, cfg, seed=0)
raw, _ = agent.sample_actions(jnp.zeros((3, 4), dtype=jnp.float32))
executed = bounds.denormalize(raw, clip=True)
replay_action = bounds.normalize(executed)

agent.save_checkpoint("learner.ckpt")
restored = QSMAgent.load_checkpoint("learner.ckpt")
```

Only request clipping when the application calls for it. Conversion is explicit. For DPPO, keep the raw endpoint and original sampling metadata in the rollout even if execution uses a transformed action. Save caller-owned replay, rollout data and RNGs separately. See [optimizer options](DESIGN.md#optimizer-settings), [action coordinates](DESIGN.md#action-coordinates) and [checkpoint requirements](DESIGN.md#learner-checkpoints), including how to supply custom modules.

## Decoded DPPO

Use `ArgmaxDecoder(N)` for N unordered categories. For naturally ordered ranks only, use `OrdinalBins(thresholds=(-.5, .5))` to define three intervals on a single scalar. Choose the cuts explicitly. Both decoders require the matched Gaussian transition law, including its stochastic final step.

```python
import jax.numpy as jnp
from diffusion_rl import (
    ArgmaxDecoder, DecodedDPPOAgent, DecodedDPPOConfig, DPPODiffusionConfig, OrdinalBins,
)

decoder = ArgmaxDecoder(3)
cfg = DecodedDPPOConfig(
    decoder=decoder, actor_lr=.001, critic_lr=.001,
    critic_hidden_dims=(16,), critic_activation="elu",
    gamma=.99, gae_lambda=.95, gamma_denoising=.99, clip_epsilon=.2,
    value_loss_coef=1., use_clipped_value_loss=True, normalize_advantage=True,
    num_minibatches=1, num_epochs=1, max_grad_norm=1.,
    diffusion=DPPODiffusionConfig(
        hidden_dims=(16,), activation="mish", time_dim=4, steps=2,
        clip_sampler=True, x_min=-1., x_max=1., noise_schedule="cosine",
        transition_mode="matched_gaussian", min_logprob_denoising_std=.1,
    ),
)
agent = DecodedDPPOAgent(obs_dim=4, act_dim=decoder.latent_dim, cfg=cfg, seed=0)
latent, extras = agent.sample_actions(jnp.zeros((2, 4), dtype=jnp.float32))
categories = extras["executed_actions"]  # int32 [2,1], zero-based
```

Execute `categories`. Keep `latent` in `RolloutBatch.actions`, stack every metadata field over time and pair each row with the outcome of the category actually executed. Discard a rollout if the caller substituted actions. The optimizer still scores continuous reverse transitions. The returned scores cannot be used as category probabilities. See the [rollout contract](DESIGN.md#decoded-dppo) and [tested update examples](tests/test_decoded_dppo.py).

## Choosing networks

Given a Phase 2 DPMD config `cfg`, this selects a residual predictor, a smaller observation encoder and a Simba backbone for each Q. With an explicit predictor or critic backbone, clear the corresponding MLP shorthand to avoid conflicting settings.

```python
from dataclasses import replace
from diffusion_rl import DPMDAgent
from diffusion_rl.networks import Network

diffusion = replace(
    cfg.diffusion, hidden_dims=None, activation=None,
    predictor=Network("residual", (64, 32), "silu", multiplier=2),
    conditioner=Network("mlp", (32,), "elu"),
    time_embedding="positional", time_dim=16,
)
cfg = replace(
    cfg, diffusion=diffusion, critic_hidden_dims=None, critic_activation=None,
    critic_backbone=Network("simba", (64, 64), "relu"),
)
DPMDAgent.capabilities.check(action_type="continuous", critic="twin_scalar_q")
agent = DPMDAgent(obs_dim=4, act_dim=2, cfg=cfg, seed=0)
```

The same role settings work for DPPO with a scalar V instead of twin Q. Its actor must be deterministic given the current noisy action, time and observation. See [model contracts](DESIGN.md#model-configuration), [custom modules and batch checks](tests/test_interfaces.py) and [schedule settings](ALGORITHMS.md#schedule-settings).

## Conditional vector denoisers

Starting with the QSM `cfg` from the off-policy example, choose one of these two predictors. Each acts on the coordinates of a single noisy action. The time embedding, observation encoder and critic remain independent.

```python
from dataclasses import replace
from diffusion_rl.networks import Transformer, UNet1D

unet = UNet1D(channels=(16, 32), groups=4, conditioning="film")
transformer = Transformer(depth=2, model_dim=32, num_heads=4, ffn_dim=64)
diffusion = replace(cfg.diffusion, hidden_dims=None, activation=None, predictor=unet)
agent = QSMAgent(4, 2, replace(cfg, diffusion=diffusion), seed=0)

other = replace(diffusion, predictor=transformer)
attention_agent = QSMAgent(4, 2, replace(cfg, diffusion=other), seed=0)
```

The default `patch_size=1` gives one position per coordinate. Larger patches must divide the action width. Use U-Net locality only when adjacent coordinates have a meaningful order. Both return the original action width and support [learner checkpoints](DESIGN.md#learner-checkpoints). DPPO requires zero actor dropout. See [shape, conditioning and architecture options](DESIGN.md#conditional-vector-denoisers). Image observations and action sequences remain outside this interface.

## Start here

| File | Purpose |
|---|---|
| [AGENTS.md](AGENTS.md) | Mandatory coding-agent instructions and project constraints |
| [DESIGN.md](DESIGN.md) | Core architecture, API, model and configuration contracts |
| [ALGORITHMS.md](ALGORITHMS.md) | Algorithm contracts, network requirements and action-space policy |
| [UPSTREAM.md](UPSTREAM.md) | FlowRL static source audit, reuse map, caveats and pinned commit |
| [ROADMAP.md](ROADMAP.md) | Implementation order, verification gates and current status |
| [DECISIONS.md](DECISIONS.md) | Implementation decisions and scope boundaries |
| [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) | FlowRL MIT notice included with the package |
| [START_CODEX.md](START_CODEX.md) | Historical bootstrap instructions and Git workflow |

## Goals
- Use pinned FlowRL behavior with the [documented local corrections](DECISIONS.md#pre-release-stabilization).
- Start with continuous diffusion policies for arbitrary fixed-dimensional numerical observations and continuous actions; optional discrete actions only on validated methods.
- Provide a clean, simulator-independent library. Different downstream applications can import the same package; they need not use Gymnasium or any specific simulator.
- Provide independently configurable denoising and critic architectures, including user-supplied compatible Flax modules.
- Expose meaningful algorithm, schedule, solver, model and optimizer parameters with documented constraints.

## Non-goals
No conventional RL baselines, environment runners, benchmarks, plotting, tuning systems, offline RL, imitation learning, trajectory planners, discrete diffusion, flow-only policy methods, or purpose-built acceleration/distillation methods in the initial core. External benchmarks are explicitly deferred.

## Upstream
[FlowRL](https://github.com/typoverflow/flow-rl), pinned revision [bae22f4cad3f9ce0a220aceb877b0e979de89808](https://github.com/typoverflow/flow-rl/commit/bae22f4cad3f9ce0a220aceb877b0e979de89808). The extraction retains the [FlowRL MIT license](THIRD_PARTY_NOTICES.md). See [UPSTREAM.md](UPSTREAM.md) for source paths, object IDs and changes. The repository also includes its own [MIT license](LICENSE).

## Development
Work on a development branch and submit a pull request for review. Keep changes within the authorized roadmap phase.
