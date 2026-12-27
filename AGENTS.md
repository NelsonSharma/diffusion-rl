# Instructions for coding agents

## Authority and starting point

This repository is a standalone Python/JAX library for online RL with continuous diffusion actors. Start from the latest accepted code and documentation. Do not assume access to any preceding chat, another project, or prior user files.

Before implementation or substantive edits, read:
- README.md (scope and navigation)
- DESIGN.md (architecture and interfaces)
- ALGORITHMS.md (method contracts and compatibility)
- UPSTREAM.md (pinned FlowRL source audit and provenance)
- ROADMAP.md (ordered work, acceptance gates, and status)
- DECISIONS.md (settled constraints and unresolved decisions)
- THIRD_PARTY_NOTICES.md (required upstream notice)

Treat these documents as the design baseline. Explicit later instructions from the repository owner take priority. Resolve conflicts with the owner; update relevant documents when decisions change. Do not claim an implementation or test exists unless it does.

## Non-negotiable scope

- Python, JAX, Flax Linen, Optax; prefer reuse of audited FlowRL source over independent reimplementation. Use the pinned upstream revision in UPSTREAM.md initially.
- Online, model-free RL with continuous diffusion actors. No discrete diffusion models.
- Retain original algorithm objectives, probability laws, critic semantics and update rules. Do not silently replace them with convenient alternatives.
- Initial collection: DPMD and DPPO first; DACER, QVPO, QSM, SDAC, iDEM next, subject to source and dependency verification. DIPO/DIME are later candidates, not initial requirements.
- No conventional RL agents (PPO, SAC, TD3, DQN, TD7, etc.), offline agents, flow-only agents, imitation learning, planners, actor acceleration/distillation projects, successor-representation methods, or benchmark-specific logic. Generic math helpers can be extracted from otherwise excluded modules, with attribution.
- **Core library must never import or depend on benchmark projects.** No environment creation/step/reset, reward definitions, benchmark runners, benchmark presets, sweeps, plotting, experiment tracking services or standard baselines in core. No mandatory Gymnasium, MuJoCo, DMControl, IsaacLab or robotics dependencies. Generic training data, replay buffers, math, update functions and serialization are fine.
- Do not create benchmark projects until separately requested. Synthetic unit/integration fixtures for correctness are allowed; do not turn these into benchmark runs.
- Continuous actions are the primary supported space. Do not advertise discrete support unless independently validated for a specific algorithm. No forced argmax gradients, straight-through estimators, Gumbel relaxations, invented continuous critics or changes of entropy meaning solely to enable discrete actions. Unsupported combinations must fail clearly. See ALGORITHMS.md.
- Denoiser, observation encoder/conditioning, timestep embedding, Q/value backbones and heads must be independently configurable when mathematically compatible. Support custom compatible Flax modules, preserve role-specific output/gradient contracts. Do not tie actor and critic architecture choices together.
- Expose all meaningful supported mathematical and architectural parameters. Do not expose inert parameters as working options. Validate ranges, shapes, solver compatibility, and incompatible combinations; defaults must not depend on environments.
- Maintain upstream attribution, MIT notice, and reproducible pinned source provenance. Do not claim authorship of reused algorithms or code. Preserve other applicable notices.
- No code changes without a concrete requested task. Work in small reviewable changes; do not initiate unrelated feature development.

## Engineering expectations

- Use the pinned FlowRL implementation as the algorithm reference. Check the code and synthetic regression cases when behavior is uncertain. Preserve the documented local corrections and opt-in variants in DECISIONS.md. Audit upstream before copying and keep its unrelated dependencies out of the package.
- Prefer a minimal dependency graph and public API, explicit JAX state/RNG semantics and small pure mathematical primitives. Keep generic numerical training operations independent of host collection.
- Separate on-policy and off-policy batch contracts. Preserve termination versus truncation, policy snapshot/chain data where required, and complete resumable learner state.
- Type and document public APIs, including shape, dtype, bounds, stochastic semantics and any JIT/static restrictions. Do not claim every hyperparameter can change without recompilation.
- Maintain tests for mathematical invariants, shape/batching, config, custom modules, gradients, sampling/log likelihood consistency, serialization and source parity.
- Include CPU-only smoke tests and package import tests with no installed simulator libraries. Measure JAX timing only when requested, including warmup/device synchronization.
- No hardcoded file paths, account credentials, machine assumptions, GPU ordinals, environment IDs or secret values.
- Pin dependency versions after testing compatibility; CPU is supported independently of GPU setup. Do not require a CUDA-specific wheel for all installations.
- Use a development branch and a small pull request for meaningful changes; report actual tests and failures, material decisions and limitations. Never publish, push, merge or change visibility contrary to owner instructions or repository permissions.

## Continuing development

Use ROADMAP.md to identify the accepted baseline and the gate for the requested phase. Work only within the owner's authorized scope. Do not start a benchmark, discrete research variant, or a broad rewrite. Keep documentation current with implemented behavior, unresolved issues, deviations from upstream and actual test results. Record owner acceptance separately from implementation and test status.
