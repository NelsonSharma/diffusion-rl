# Diffusion RL library (working title)

A standalone Python/JAX library for online reinforcement learning with **continuous diffusion policies**. The library provides algorithms and reusable mathematical, neural-network and state/data components. Applications own environments, collection loops, experiment budgets, evaluation and benchmarking.

This is a **documentation-only repository bootstrap**. No library code, dependency lock, environment runner, or benchmark has been implemented. Nothing here asserts that an algorithm has been tested.

## Start here

| File | Purpose |
|---|---|
| [AGENTS.md](AGENTS.md) | Mandatory coding-agent instructions and project constraints |
| [DESIGN.md](DESIGN.md) | Core architecture, API, model and configuration contracts |
| [ALGORITHMS.md](ALGORITHMS.md) | Initial algorithms, paper links, network requirements, action-space policy |
| [UPSTREAM.md](UPSTREAM.md) | FlowRL static source audit, reuse map, caveats and pinned commit |
| [ROADMAP.md](ROADMAP.md) | Implementation order, verification gates and current status |
| [DECISIONS.md](DECISIONS.md) | Decisions made in planning and outstanding issues |
| [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) | Upstream MIT notice to retain when code is imported |
| [START_CODEX.md](START_CODEX.md) | First-task prompt and Git workflow |

## Goals
- Reuse verified open source from FlowRL, preserving the original published methods.
- Start with continuous diffusion policies for arbitrary fixed-dimensional numerical observations and continuous actions; optional discrete actions only on validated methods.
- Provide a clean, simulator-independent library. Different downstream applications can import the same package; they need not use Gymnasium or any specific simulator.
- Provide independently configurable denoising and critic architectures, including user-supplied compatible Flax modules.
- Expose meaningful algorithm, schedule, solver, model and optimizer parameters with documented constraints.

## Non-goals
No conventional RL baselines, environment runners, benchmarks, plotting, tuning systems, offline RL, imitation learning, trajectory planners, discrete diffusion, flow-only policy methods, or purpose-built acceleration/distillation methods in the initial core. External benchmarks are explicitly deferred.

## Upstream
[FlowRL](https://github.com/typoverflow/flow-rl), pinned planning revision [bae22f4cad3f9ce0a220aceb877b0e979de89808](https://github.com/typoverflow/flow-rl/commit/bae22f4cad3f9ce0a220aceb877b0e979de89808). [Paper](https://arxiv.org/abs/2603.27450). MIT-licensed upstream source may be selectively reused with the required notices. This repository is independent; no third-party implementation is bundled in the bootstrap. The owner will decide the license for new original code before distribution. See UPSTREAM.md and THIRD_PARTY_NOTICES.md.

## Development
Create this repository under the owner's account (private recommended) and configure Codex access. Use branches and pull requests. Keep these files current as decisions evolve; do not rely on previous chat history.
