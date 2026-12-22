# Decision record

This record supersedes earlier exploratory plans. It is intentionally about this new library only, not unrelated previous work or chats.

## Settled
- D01: A reusable library, not a benchmarking framework. Code and specifications stored in the owner's GitHub repository. Downstream benchmarks are independent and deferred.
- D02: Online diffusion-based RL only, continuous diffusion models, no conventional baselines or other algorithm families inside the core.
- D03: Python is essential; JAX is acceptable and preferred because audited FlowRL already implements relevant methods. PyTorch is no longer a requirement. Do not support multiple backends initially.
- D04: Reuse FlowRL's actual source where applicable, not reinvent all algorithms. Selective extraction into an independent private repo recommended; pin revision and preserve MIT notice, attribution and upstream path record.
- D05: Prioritize DPMD and DPPO; reuse DACER, QVPO, QSM, SDAC, iDEM as verification proceeds. DIPO/DIME may be added later; no commitment to implement from scratch now.
- D06: Continuous actions are mandatory initial support. Discrete actions are desirable but not forced. If an algorithm would require nontrivial changes, approximations or questionable conventions, leave it continuous-only. Every discrete option must be separately justified and tested. No discrete diffusion. DPPO is the first candidate to investigate, not a promised feature.
- D07: Network architecture choices independently configurable: denoiser, condition/time embeddings, Q/V backbones and heads; user-defined Flax networks. Reuse MLP/ResidualMLP/Simba/BroNet where compatible. Conditional U-Net/transformer later as optional generic components; no invented image/sequence support.
- D08: Expose meaningful config knobs, including diffusion steps, compatible samplers/schedules, dimensions and optimizer options; validate all supported combinations. Keep original algorithm-specific mathematical output/gradient requirements.
- D09: Keep environment dependencies, training loops, benchmark-specific things, conventional baselines and experiment evaluation out of core. Optional integration must not become mandatory or be added before requested; generic data utilities and synthetic tests are allowed.
- D10: GitHub is authoritative; branch/PR iteration, docs updated with changes. The owner will create and connect repository. No need for chat history or transfer of code during routine work.

## Phase 1 decisions

- D11. Use the working distribution name `diffusion-rl` and Python import `diffusion_rl`. Keep the repository MIT license as supplied and carry the FlowRL MIT notice separately. The public review branch is authorized. Merging and releasing remain separate decisions.
- D12. Limit the initial package to the upstream MLP and continuous DDPM paths of DPMD and DPPO. Config dataclasses expose the settings used by those paths. The tested CPU versions are recorded in `constraints-cpu.txt`. Accelerator testing is deferred.
- D13. Preserve the upstream DPPO chain scores, constant clipping and timeout approximation pending the parity audit. Preserve DPMD's stochastic best-of-N ranking and apply the owner-approved shape fix for one candidate. See [ALGORITHMS.md](ALGORITHMS.md#phase-1-behavior-and-open-questions).
- D14. Use external transition and rollout batches, derive DPPO minibatch size from rollout axes and leave behavior-policy identity with the caller. Omit the upstream partial checkpoint interface until full resumption can be addressed.

## Open (resolve before relevant work; do not block unrelated phases)
- Confirm final package name and release licensing with the owner before a release. Retain the upstream notices.
- Broader Python and accelerator support and a release dependency lock.
- Final public API naming, JAX state facade and data representations; evolve from tested upstream, document stable contracts.
- Full source parity and mathematical correctness findings, especially DPPO likelihood consistency and DACER distributional loss; validate before changing upstream formulas.
- Exact supported sampler/parameterization combinations per algorithm; only publish validated combinations.
- Whether compatible custom modules need mutable collections, or initially support a narrower Flax contract.
- Whether DPPO can support a simple discrete decoder without altered learning law and validated data/entropy semantics. Others remain continuous-only unless independently justified. No mandatory discrete support milestone.
- Any benchmark projects, environment selections, metrics and comparison baselines belong to later separate work, not the core plan.

[ROADMAP.md](ROADMAP.md) records the checks performed on the initial extraction. The broader API and network designs are still proposals.
