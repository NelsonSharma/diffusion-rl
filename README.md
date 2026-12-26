# Diffusion RL library (working title)

A standalone Python/JAX library for online reinforcement learning with **continuous diffusion policies**. The library provides algorithms and reusable mathematical, neural-network and state/data components. Applications own environments, collection loops, experiment budgets, evaluation and benchmarking.

**Phase 3 ready for review.** Phase 2 is the accepted baseline. Continuous DPMD and DPPO support independent registered backbones and compatible Linen modules. DDPM epsilon prediction, the original MLP defaults and both DPPO transition modes remain available. See the [CPU checks and limitations](ROADMAP.md#phase-3-verification-record).

**DPPO migration.** Collect fresh rollouts and stack the metadata returned by `sample_actions`. Chain-only batches from Phase 1 lack the required per-step behavior scores. Supply the final pre-reset observation at time limits. The default `transition_mode="flowrl"` preserves the upstream sampling and approximate scoring rules. Set `transition_mode="matched_gaussian"` in `DPPODiffusionConfig` for stochastic transitions with matching joint Gaussian log densities, including the last step. See [transition laws and limitations](ALGORITHMS.md#continuous-diffusion-and-dppo).

## CPU installation and checks

Use a fresh Python 3.11 environment from the repository root. The constraints capture the tested Linux x86-64 CPU dependency versions. Omit `[test]` for a runtime-only install.

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install -c constraints-cpu.txt '.[test]'
.venv/bin/python -m pip check
.venv/bin/python -m pytest -q -W error
```

[Test settings](tests/conftest.py) and [smoke examples](tests/test_smoke.py) show both constructors and the required input arrays. The small configurations are test fixtures. See [DESIGN.md](DESIGN.md#current-interface) for sampling, state and rollout requirements.

For optional GPU use, follow [JAX installation guidance](https://docs.jax.dev/en/latest/installation.html) in a separate compatible environment, keeping JAX at 0.5.3. FlowRL uses `jax[cuda12]==0.5.3`. Accelerator installation and execution have not been tested here.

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

## Start here

| File | Purpose |
|---|---|
| [AGENTS.md](AGENTS.md) | Mandatory coding-agent instructions and project constraints |
| [DESIGN.md](DESIGN.md) | Core architecture, API, model and configuration contracts |
| [ALGORITHMS.md](ALGORITHMS.md) | Initial algorithms, paper links, network requirements, action-space policy |
| [UPSTREAM.md](UPSTREAM.md) | FlowRL static source audit, reuse map, caveats and pinned commit |
| [ROADMAP.md](ROADMAP.md) | Implementation order, verification gates and current status |
| [DECISIONS.md](DECISIONS.md) | Decisions made in planning and outstanding issues |
| [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) | FlowRL MIT notice included with the package |
| [START_CODEX.md](START_CODEX.md) | Historical bootstrap instructions and Git workflow |

## Goals
- Reuse verified open source from FlowRL, preserving the original published methods.
- Start with continuous diffusion policies for arbitrary fixed-dimensional numerical observations and continuous actions; optional discrete actions only on validated methods.
- Provide a clean, simulator-independent library. Different downstream applications can import the same package; they need not use Gymnasium or any specific simulator.
- Provide independently configurable denoising and critic architectures, including user-supplied compatible Flax modules.
- Expose meaningful algorithm, schedule, solver, model and optimizer parameters with documented constraints.

## Non-goals
No conventional RL baselines, environment runners, benchmarks, plotting, tuning systems, offline RL, imitation learning, trajectory planners, discrete diffusion, flow-only policy methods, or purpose-built acceleration/distillation methods in the initial core. External benchmarks are explicitly deferred.

## Upstream
[FlowRL](https://github.com/typoverflow/flow-rl), pinned revision [bae22f4cad3f9ce0a220aceb877b0e979de89808](https://github.com/typoverflow/flow-rl/commit/bae22f4cad3f9ce0a220aceb877b0e979de89808). [Paper](https://arxiv.org/abs/2603.27450). The extraction retains the [FlowRL MIT license](THIRD_PARTY_NOTICES.md). See [UPSTREAM.md](UPSTREAM.md) for source paths, object IDs and changes. The repository also includes its own [MIT license](LICENSE).

## Development
Work on a development branch and submit a pull request for review. Keep changes within the authorized roadmap phase.
