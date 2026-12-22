# Development roadmap, gates and status

Status at bootstrap: documentation only; no algorithms copied, no package/test code, no benchmark, no Git operation performed by the assistant.

Work in small commits/PRs with acceptance checks. Do not move to speculative features before continuous core parity. The following phases are guidelines, not an instruction to implement all work in a single task.

## Phase 1 — Upstream audit, minimal package extraction
- [ ] Read all planning files and pinned upstream tree. Record exact source paths/SHAs, transitive imports and applicable licenses, preserve notices.
- [ ] Create minimal packaging with tested CPU dependencies, optional hardware setup; remove unrelated mandatory dependencies (Gymnasium, simulators, W&B, plotting, Hydra, native extension if not needed).
- [ ] Extract DPMD/DPPO and shared continuous diffusion, model, critic, math, config and data pieces. Extract only GAE/clipped value/minibatch/advantage helpers from PPO. Resolve imports without excluded conventional/offline/flow methods.
- [ ] Establish import and basic unit tests, no benchmark runner.
Gate: clean import in a simulator-free CPU Python environment; provenance and third-party notices accurate; initial test results reported; no environment code or conventional agent exports. Do not claim full algorithm parity at this stage.

## Phase 2 — Continuous diffusion and initial algorithm parity
- [ ] Validate forward noise coefficients, schedules, shapes, grid, reverse transitions and solver outputs on tiny deterministic-key/synthetic examples.
- [ ] Preserve and test DPMD and DPPO update mechanisms; compare source/official paper and upstream small-batch outputs under controlled params/keys where feasible.
- [ ] Audit DPPO probability computation vs sampler, deterministic final step, clipping, policy snapshots, behavior metadata and GAE masks; document exact variant, do not silently switch objectives.
- [ ] Expose verified configs; reject unsupported combinations rather than silently ignore fields.
Gate: each initial algorithm can initialize, sample, update on supplied synthetic data, returns finite metrics; verified reproducibility and documented expected shapes, original semantics and limitations.

## Phase 3 — Model/interface generalization
- [ ] Separate noise predictor, conditioning/time embedding, Q/V backbone and role-specific head choices.
- [ ] Expose registered MLP/residual/Simba/BroNet networks where verified and allow user-provided compatible Flax modules/factories.
- [ ] Remove hardcoded condition widths/schedule settings where mathematically safe; audit live/inert fields (incl. DPPO clip scheduling). Independent architecture configs, shape and gradient contract tests.
- [ ] Define public API, capability checks, generic batch data, replay/rollout semantics; no environment collector.
Gate: changing compatible registered or custom backbones requires no changes to algorithm update math; source-parity defaults remain reproducible; invalid network/config rejected explicitly.

## Phase 4 — Reuse remaining selected agents
- [ ] Integrate DACER, QVPO, QSM, SDAC, iDEM with the same common infrastructure.
- [ ] Preserve special critic head, ensembles, target/reference policies, entropy coefficients and running stats, optimizers and actor update schedules.
- [ ] Check each against pinned code/original paper, record known corrections separately with regression tests.
Gate: all integrated agents import without simulator deps, sample/update on compatible synthetic data, have documented contracts and finite metrics. Exclude unverified methods from supported list rather than faking results.

## Phase 5 — Complete configuration, state and packaging
- [ ] Consolidate typed config, validation, meaningful schedule and optimizer options, action normalization and bounds. Validate unsupported sampler/prediction/action/model combinations, JIT-static requirements.
- [ ] State save/restore includes optimizer slots, RNG keys, target/reference models, update counters, running statistics, entropy/temp and other required values. Full-restart next-update/sample equivalence test.
- [ ] Minimal installable package, dependency/lock testing on CPU, optional hardware instructions, import tests without optional libs, docstrings, external interface docs.
Gate: clean install/import, passing correctness suite, no environment/experiment imports, public interface documented and source provenance complete. Initial continuous core release may occur here with owner's approval.

## Phase 6 — Optional additional networks
- [ ] Conditional 1D U-Net; configurable shape/conditioning/time embeddings and exact epsilon output.
- [ ] Conditional transformer; configurable depth/heads/model/FFN dimensions and supported shapes.
- [ ] Validate with generic synthetic tests and compatible agents. No forced changes to mathematical update, unsupported image/sequence claims, or environment-specific assumptions.
Gate: compatible network contract tests and stable existing defaults; no claim of universal architecture applicability if unsupported.

## Phase 7 — Optional discrete compatibility research
- [ ] Assess DPPO latent continuous action + deterministic decoder (argmax for unordered categories; scalar bins only for ordinal) for exact stochastic chain update and reward semantics; document derivation and limitations before implementation.
- [ ] Preserve latent samples, executed actions and chain metadata; independent tests including unsupported configuration errors.
- [ ] Investigate DPMD/QVPO only if original objective/critic/regularization can remain meaningful without substantial new assumptions. Do not force DACER/QSM/iDEM/SDAC across gradient or entropy issues.
Gate: approve only independently justified and tested algorithms/decoders; do not require any discrete support for continuous release. No ST/Gumbel, artificial gradients or discrete diffusion as a shortcut. Do not change established algorithm silently. Stop here if adaptation requires new research; ask owner.

## Deferred explicitly
DIPO/DIME and further online diffusion approaches only on request. No benchmark projects, experiment scripts, environment-specific hyperparameters, conventional baselines, training curves, execution budgets, simulator setup or benchmark results in the core. Downstream benchmark design/implementation is a separate repository/task after owner approval.

## Global acceptance checklist
- [ ] Only diffusion-online agents exported, no benchmark dependencies or conventional agents.
- [ ] Mathematical fidelity tracked to upstream and paper; unsupported action/model/solver combinations fail clearly.
- [ ] Model roles/backbones independent and configurable; no inert public options; custom modules documented.
- [ ] Continuous action coordinate conventions and terminal/truncation semantics correct and tested.
- [ ] Shape, numerical invariants, gradients, RNG, likelihood/behavior snapshot, update, serialization and import tests performed; actual failures/limits recorded.
- [ ] Source provenance and license notices retained; new license decision explicit before release.
- [ ] Worktree clean or intentionally documented, reviewed commits, README and design docs updated.
