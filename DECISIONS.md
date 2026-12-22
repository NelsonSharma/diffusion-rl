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

## Open (resolve before relevant work; do not block unrelated phases)
- Final project/package name and license for newly authored code; working name diffusion_rl. Required upstream notices remain regardless.
- Exact minimal extraction and dependency lock, optional CPU/GPU install steps; establish by tests.
- Final public API naming, JAX state facade and data representations; evolve from tested upstream, document stable contracts.
- Full source parity and mathematical correctness findings, especially DPPO likelihood consistency and DACER distributional loss; validate before changing upstream formulas.
- Exact supported sampler/parameterization combinations per algorithm; only publish validated combinations.
- Whether compatible custom modules need mutable collections, or initially support a narrower Flax contract.
- Whether DPPO can support a simple discrete decoder without altered learning law and validated data/entropy semantics. Others remain continuous-only unless independently justified. No mandatory discrete support milestone.
- Any benchmark projects, environment selections, metrics and comparison baselines belong to later separate work, not the core plan.

No code or tests have been executed for the new library. The audit was a source review. Decisions about proposed file layout and architecture details are recommendations subject to practical verified constraints.
