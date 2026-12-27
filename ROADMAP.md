# Development roadmap, gates and status

**All seven phases and stabilization are complete for repository use.** The owner selected pinned FlowRL behavior with the documented local corrections and authorized direct integration on main. See [verification](#stabilization-verification) and the [environment integration example](README.md#connect-your-environment).

**Phase 1 accepted.** The owner reviewed and merged [PR #1](https://github.com/NelsonSharma/diffusion-rl/pull/1) into main at `5c9f15a`. **Phase 2 accepted by the owner** on main at `bf5e2c0`. **Phases 3 and 4 accepted** on main at `aa57a12` and `bf7e5cf` respectively. **Phase 5 implemented on main** at `b26f7a9` and used as the owner-designated baseline for Phase 6. **Phase 6 implemented on main** at `7de913f`. **Phase 7 implemented** with owner authorization for direct integration on main. This records implementation separately from owner review. No release or deferred work.

Work in small commits/PRs with acceptance checks. Do not move to speculative features before continuous core parity. The following phases are guidelines, not an instruction to implement all work in a single task.

## Phase 1 — Upstream audit, minimal package extraction
- [x] Read all planning files and pinned upstream tree. Record exact source paths/SHAs, transitive imports and applicable licenses, preserve notices.
- [x] Create minimal packaging with tested CPU dependencies, optional hardware setup; remove unrelated mandatory dependencies (Gymnasium, simulators, W&B, plotting, Hydra, native extension if not needed).
- [x] Extract DPMD/DPPO and shared continuous diffusion, model, critic, math, config and data pieces. Extract only GAE/clipped value/minibatch/advantage helpers from PPO. Resolve imports without excluded conventional/offline/flow methods.
- [x] Establish import and basic unit tests, no benchmark runner.

Gate: clean import in a simulator-free CPU Python environment; provenance and third-party notices accurate; initial test results reported; no environment code or conventional agent exports. Do not claim full algorithm parity at this stage.

### Phase 1 verification record

- Rechecked the merged tree against the reviewed branch before starting Phase 2. The files matched, all five tests passed with warnings treated as errors, and the dependency check, source manifest and license comparison passed. No Phase 1 blockers remained.

- Verified FlowRL commit `bae22f4cad3f9ce0a220aceb877b0e979de89808`, its tree, source imports, build declarations and license. [UPSTREAM.md](UPSTREAM.md#phase-1-source-manifest) records the selected files, hashes, changes and exclusions.
- Built a source archive and pure Python wheel. Checked both licenses in the wheel against the repository and the FlowRL notice against its pinned LICENSE. The wheel contains only `diffusion_rl` modules and distribution metadata.
- Tested Linux x86-64 CPU with CPython 3.11.18, JAX and jaxlib 0.5.3, Flax 0.10.5, Optax 0.2.5, NumPy 1.26.4 and pytest 8.4.2. See [CPU constraints](constraints-cpu.txt) and [install instructions](README.md#cpu-installation-and-checks). The runtime-only wheel imported in a fresh environment without FlowRL, simulator libraries, logging services or CUDA packages. `uv pip check` passed before and after installing test requirements. A separate clean pip installation following the README also passed `pip check` and all five tests.
- The initial run passed five tests with a Flax warning about an ignored DPMD critic keyword. Removed the unused keyword. **5 passed** with `python -m pytest -q -W error` on the editable installation and `python -I -m pytest -q -W error` on the installed wheel. These cover isolated imports and exports, invalid config, DPMD single-candidate vector shape, CPU sampling and one synthetic update per agent with finite metrics. The smoke tests also check DPMD reward shape rejection and DPPO chain dimensions and final action.
- Phase 1 deferred the [DPPO score, snapshot and timeout questions](ALGORITHMS.md#continuous-diffusion-and-dppo), controlled source comparisons, broader config and shape validation, complete learner serialization and accelerator verification. No upstream training run, simulator test, benchmark, discrete adaptation or new network was undertaken.

## Phase 2 — Continuous diffusion and initial algorithm parity
- [x] Validate forward coefficients, linear and cosine schedules, grid, broadcasting, randomness, DDPM reverse transitions and history on controlled synthetic inputs.
- [x] Verify DPMD and DPPO updates against the pinned code. See [comparisons and deviations](UPSTREAM.md#phase-2-comparisons).
- [x] Audit DPPO clipping, final noise, scores, old-policy identity and GAE. Retain default FlowRL scores, implement the approved matched Gaussian option, require saved step scores and bootstrap timeouts from the final observation.
- [x] Validate the supported settings and reject invalid counts, nonfinite settings, unsupported modes, bad shapes and inconsistent rollout metadata. See [the interface](DESIGN.md#current-interface).

**Gate met on synthetic CPU inputs.** Both agents initialize, sample reproducibly and update with finite metrics on the tested cases. The unchanged default transition behavior and approved departures are recorded in [D15–D18](DECISIONS.md#phase-2-decisions).

### Phase 2 verification record

- On Linux x86-64, CPython 3.11.18 and the same [CPU constraints](constraints-cpu.txt), `python -m pytest -q -W error` passed **42 tests** on the editable install. A separate clean environment installed the built wheel and test dependencies. `uv pip check` and `python -I -m pytest -q -W error` passed there too (**42 tests**). Both packaged license files matched. An archive check found that setuptools omitted the shared test fixtures from the source distribution. The manifest now includes all test modules. All 42 tests passed from the extracted archive against the installed wheel. No new dependencies.
- One initial float64 reference check differed from the float32 cosine score by 5.98e-5 at the high-noise endpoint. The small signal coefficient magnifies rounding. The test now uses relative tolerance 2e-5 and absolute tolerance 1e-5 instead of absolute tolerance 5e-5 alone. No algorithm change was made for this test.
- Direct fixed-key comparison with the pin gave exact DPMD agreement through three updates. The DPPO example without timeouts matched sampling exactly and stayed within 6e-8 absolute error on metrics and numerical learner state. Tests also check DPMD reference cadence, target EMA, temperature, the twin-Q backup, and sampled-vector selection.
- Independent checks cover matched Gaussian means, noise and log densities, uncensored tail gradients, frozen denominators, ratio clipping, clipped value loss, minibatches, terminal/timeout masks, optimizer steps and stale-rollout rejection. The public API now requires fresh DPPO metadata. See [migration notes](README.md).
- These tests establish small-case correctness and regression coverage. The default DPPO scores remain approximate, the caller must ensure a single behavior policy and correct final observations, and the matched sampler can exceed action bounds. No claim of universal parity, long-run stability, GPU execution or benchmark performance. Phase 2 deferred full checkpointing and model generalization.

## Phase 3 — Model/interface generalization
- [x] Separate the epsilon predictor, observation encoder, time embedding, time projection, fusion, critic features and scalar head. Preserve DPMD twin Q and DPPO state V.
- [x] Verify and register MLP, residual MLP, Simba and BroNet. Support compatible Linen modules and factories. See the [model contracts](DESIGN.md#model-configuration) and [source audit](UPSTREAM.md#phase-3-model-audit).
- [x] Expose condition widths and [continuous schedule settings](ALGORITHMS.md#schedule-settings). Keep DPPO clipping constant. Test independent choices, shape, dtype, parameter and input gradients, dropout RNGs and invalid combinations.
- [x] Expose capability and batch checks. Document external transition replay, rollout ordering, behavior data and timeout handling. No collector.

**Gate checked on synthetic CPU cases.** Compatible model changes require no edits to algorithm losses or update schedules. The original constructor defaults still match the accepted baseline.

### Phase 3 verification record

- Started from `bf5e2c0`. All 42 existing tests passed on the clean baseline with warnings treated as errors.
- Linux x86-64 CPU, CPython 3.11.18 and the unchanged [constraints](constraints-cpu.txt). **74 tests passed** with `python -m pytest -q -W error` on the editable install and **74 passed** with `python -I -m pytest -q -W error` on a fresh wheel install. `uv pip check` and the README model example passed there. Verified both archives against the source modules and license files, and verified every test and fixture in the source archive. No dependency changes.
- Replayed fixed-key cases against the Phase 2 wheel using the CPU fixtures and seed 0. Compared sampling metadata, one update, metrics, learner arrays, optimizer state, RNGs and the next sample. The 101 DPMD and 80 per-mode DPPO numerical leaves matched exactly, including a timeout in each DPPO case.
- Repeated the [pinned comparison](UPSTREAM.md#phase-2-comparisons). Default initialization and sampling matched exactly. DPMD matched through three updates. Maximum absolute DPPO differences were 5.96e-8 for metrics and 2.98e-8 for state. Only the external FlowRL harness emitted the known ignored-keyword warning. Registered backbone and time embedding results matched the source on the [controlled inputs](UPSTREAM.md#phase-3-model-audit).
- An initial custom-grid matched Gaussian score check differed by 3.52e-5 with an absolute tolerance of 2e-5. The independent reference now evaluates the transition in float64 and compares with absolute and relative tolerances of 2e-5. No sampling or scoring equation changed.
- [Network tests](tests/test_networks.py) cover all four families with JIT, vmap and gradients. [Interface tests](tests/test_interfaces.py) exercise mixed-model updates, custom heads, explicit dropout streams, invalid outputs, unsupported state and batch checks. [Schedule tests](tests/test_schedules.py) check DPMD reference and online coefficients, DPPO matched scores, invalid grids and inactive clipping fields.
- Limitations remain. Model checks cannot prove custom outputs have the intended meaning or useful gradients. Unhandled mutable collections are rejected. DPPO requires the caller to preserve the behavior actor and final observations. Default scores remain approximate and matched actions can exceed bounds. No checkpoint API, accelerator validation, long training runs or benchmarks. See [D19–D22](DECISIONS.md#phase-3-decisions).

## Phase 4 — Reuse remaining selected agents
- [x] Integrate DACER, QVPO, QSM, SDAC and the FlowRL iDEM adaptation with the shared DDPM, model registry, off-policy interface and batch checks.
- [x] Preserve the Gaussian return head, scalar ensembles, targets, temperature and entropy state, running statistics, optimizers and update schedules.
- [x] Check each against the pinned implementation. Record [source comparisons](UPSTREAM.md#phase-4-cross-checks) and [regressions](tests/test_online.py).

**Synthetic CPU gate met.** All five additions import without simulators, sample complete vectors and update with finite metrics on the tested inputs. See [update contracts](ALGORITHMS.md#phase-4-update-contracts) and the [subsequent corrections](#pre-release-stabilization).

### Phase 4 verification record

- Started from accepted main `aa57a12`. All 74 baseline tests passed with warnings treated as errors. Verified the [FlowRL sources and licenses](UPSTREAM.md#phase-4-source-manifest).
- Linux x86-64 CPU, CPython 3.11.18, JAX 0.5.3 and [CPU constraints](constraints-cpu.txt). **102 passed** in the editable install with `python -m pytest -q -W error`. The fresh base wheel passed `uv pip check` and the README QSM example without scikit-learn. After installing the test extra, `uv pip check` passed and **102 passed** from the extracted source archive against the installed wheel with `python -I -m pytest -q -W error`. Both archives' modules and license files matched the repository, as did the source archive's test files.
- Replayed seed 0, four transitions, observation width 4, action width 2 and two denoising steps against the pin. Across two updates per agent, initial arrays, evaluation samples, numerical learner state and shared metric values matched exactly on the test CPU. The external pinned code emits the known ignored-vmap-keyword warning. Source comparison is separate from the standalone test suite.
- An early iDEM trace exposed a stale type annotation. Replaced the remaining legacy tuple annotations. The initial QVPO diagnostic shape check failed because FlowRL returns two length-one arrays. Expose scalar values while retaining the original running state. QVPO now uses the shared vector-preserving candidate selector even for a single ranked draw.
- An analytic linear critic test found that JIT differentiation of the iDEM minimum reduction on tied predictions gave mean absolute gradient scale 1.031251 while eager evaluation gave the expected 1.500001. Pairwise minimum preserved the same mathematical target, passed the analytic check and matched the pinned two-update replay. Additional tests cover score scaling, reverse bounds, sign, advantages, Gaussian heads and entropy, EMA, invalid inputs and independent DACER update periods.
- [D23–D26](DECISIONS.md#phase-4-decisions) record the accepted extraction choices. That extraction retained DACER's batch-dependent draw and QSM/iDEM exploration key reuse. The [stabilization pass](#pre-release-stabilization) supersedes both. No empirical performance, long-run stability, GPU, discrete-action or benchmark claims.

## Phase 5 — Complete configuration, state and packaging
- [x] Share [Adam settings and linear schedules](DESIGN.md#optimizer-settings) across trainable roles. Add [action bounds and explicit affine conversion](DESIGN.md#action-coordinates). Check static inputs and reject unsupported model, solver, prediction, action and optimizer combinations.
- [x] Save and restore the [complete learner](DESIGN.md#learner-checkpoints). Test identical subsequent updates and samples for all seven agents and both DPPO transition modes.
- [x] Document the public API and optional hardware setup. Verify CPU dependencies, clean wheel installation and isolated import without optional libraries.

**Phase 5 CPU gate met.** Clean installation, import isolation, source provenance and the full correctness suite passed. The [public interface](DESIGN.md#current-interface) and [installation instructions](README.md#cpu-installation-and-checks) cover the tested development package.

### Phase 5 verification record

- Started from the verified Phase 4 main commit `bf7e5cf`. All **102 baseline tests passed** with warnings treated as errors. Rechecked the [FlowRL save path and provenance](UPSTREAM.md#phase-5-state-and-configuration). [D27–D30](DECISIONS.md#phase-5-decisions) record implementation choices.
- [Settings tests](tests/test_settings.py) cover independent Adam settings, parity with Optax through the decay endpoint, conflicting schedules, JIT-static arguments, asymmetric bounds, clipping, conversion and unchanged DPPO sampling metadata. An early shared validation edit applied the off-policy sampling flag to DPPO. Restored its observation-only check and passed all 35 focused import, config and schedule tests.
- [Restart tests](tests/test_checkpoint.py) compare every learner attribute, next metrics and next samples. They cover lagged targets, dropout, optimizer and schedule counters, DACER delayed updates and entropy state, QVPO moments, DPPO rollout freshness, custom factories and incompatible files. The initial DPMD reload exposed a Python Boolean converted to a scalar array by JIT in target optimizer state. The loader handles both representations. All ten focused checkpoint tests passed after the fix.
- Tested on Linux x86-64 CPU with CPython 3.11.18 and JAX 0.5.3. A clean base wheel passed `uv pip check` and the QSM example without scikit-learn, pytest or simulators. A separate Python process restored a trained QSM checkpoint and reproduced all 87 compared leaves across the next update, exploration sample, models and RNG. With the test extra, `uv pip check` passed and all 37 external packages matched [constraints-cpu.txt](constraints-cpu.txt). Both archives' modules and license files and the source archive's tests matched the repository.
- **131 tests passed** with `python -I -m pytest -q -W error` from the extracted source archive against the installed wheel. This includes the earlier regression and source comparison fixtures. The README action conversion and checkpoint example also ran successfully. No new dependencies.
- Limits include caller-owned data, trusted snapshots and custom definitions, same-stack CPU verification, and the [existing algorithm discrepancies](ALGORITHMS.md#phase-4-update-contracts). No upstream checkpoint migration, GPU results, long-run stability or benchmark claims. Release approval remains separate.

## Phase 6 — Optional additional networks
- [x] Add a conditional [1D U-Net](DESIGN.md#conditional-vector-denoisers) with configurable patch width, channels, block count, kernel, groups, conditioning, activation and dropout. Restore exact action width across odd lengths.
- [x] Add a conditional transformer with configurable depth, model and feed-forward widths, heads, patch width, positions, conditioning, activation and dropout. Both predictors reuse the time and observation roles.
- [x] Validate synthetic shapes, conditioning gradients, independent examples, role restrictions, training, scoring and checkpoint compatibility. Retain vector observations and actions.

**Phase 6 CPU gate met.** Both optional predictors preserve the vector epsilon contract. The full suite passed, including the existing default-model and source comparison fixtures. These checks establish compatibility on the tested synthetic inputs.

### Phase 6 verification record

- Started from GitHub main `b26f7a9`. All **131 baseline tests passed** on CPU with warnings treated as errors. Rechecked the [FlowRL predictor boundary](UPSTREAM.md#phase-6-predictor-extensions). [D31–D33](DECISIONS.md#phase-6-decisions) describe the local extensions and unchanged mathematical contracts.
- **23 network checks passed** in [test_denoisers.py](tests/test_denoisers.py). They cover JIT, nested vmap, gradients through action, time, observation and parameters, custom fusion, singleton and odd lengths, non-unit patches, alternate conditioning, dropout reproducibility and invalid combinations.
- **Four agent tests passed** in [test_conditional_agents.py](tests/test_conditional_agents.py). Both predictors changed parameters after DPMD particle and DPPO rollout updates. DPMD reference copies and next samples after restore matched exactly. Matched DPPO scores agreed with summed coordinate Gaussian log densities at every tested step using the actor's reverse statistics.
- A separate installed-wheel smoke check exercised DACER, QVPO, QSM, SDAC and iDEM with both predictors. All ten combinations produced finite [4,2] samples, finite metrics and model state, and changed predictor parameters after one update. Used [off-policy settings](tests/online_inputs.py), the [four-transition batch](tests/conftest.py), seed 3 and the [same predictor sizes, conditioner and diffusion time endpoint](tests/test_conditional_agents.py) with dropout zero.
- A clean base wheel initialized both [README examples](README.md#conditional-vector-denoisers) without optional packages. It also loaded the Phase 5 QSM checkpoint and reproduced the saved next-step metrics, sample, model state and RNG exactly across 87 leaves.
- **158 tests passed** with `python -I -m pytest -q -W error` from the extracted source archive against the installed wheel on Linux x86-64 CPU, CPython 3.11.18 and JAX 0.5.3. Both the base and test installations passed `uv pip check`. All 37 external test-environment packages matched [CPU constraints](constraints-cpu.txt). Verified modules and both license files in the wheel and source archive and tests in the source archive. No additional dependencies.
- Limits include fixed-width vector inputs, action ordering assumptions and quadratic attention memory. No image or sequence interface, performance claim, accelerator validation or change to the [known method differences](ALGORITHMS.md#phase-4-update-contracts).

## Phase 7 — Optional discrete compatibility research
- [x] Document [the latent-chain derivation and limits](ALGORITHMS.md#phase-7-derivation-for-decoded-dppo) before implementation. Retain exact matched Gaussian transition scores and use the rewards of the executed categories.
- [x] Add opt-in [decoded DPPO](DESIGN.md#decoded-dppo) for one unordered category or ordinal rank. Preserve latent samples, execution records and chain metadata. Test both decoders and reject unsupported configurations.
- [x] [Assess the six off-policy methods](ALGORITHMS.md#why-the-other-agents-remain-continuous). Keep them continuous-only. No change to critics, entropy, gradients or discrete diffusion scope.

**Gate limited to two deterministic maps and matched DPPO.** Further adaptations require separate review and research. The original continuous implementation remains the default. No categorical likelihood claim, discrete diffusion, straight-through gradient or Gumbel relaxation.

### Phase 7 verification record

- Started from verified GitHub main `7de913f`. The focused baseline passed **35 tests** covering DPPO, configuration, interfaces and isolated import. Rechecked [the FlowRL source](UPSTREAM.md#phase-7-decoded-dppo). Recorded the derivation in `b513979` before implementation. See [D34–D36](DECISIONS.md#phase-7-decisions).
- [14 focused tests](tests/test_decoded_dppo.py) passed with warnings treated as errors. Tests include argmax ties, ordinal boundaries, float32 threshold ordering, shape and dtype checks, unsupported agents, incompatible configuration and rejection of missing, inconsistent or stale records. For both maps, fixed-key Gaussian draws reproduced analytic category probabilities and score derivatives within absolute tolerances of 0.01 and 0.015.
- Synthetic updates used the executed category to pick the reward. For both maps the CPU tests matched continuous DPPO exactly on raw samples, chain metadata, update metrics, actor and critic state including optimizer slots. They preserved the recorded scores and rejected stale rollouts. These comparisons use matched continuous DPPO, independent of the pinned FlowRL regression tests.
- In a clean base-wheel environment without scikit-learn, pytest or simulators, the [README example](README.md#decoded-dppo) initialized. Separate Python processes saved and restored a trained learner for each decoder. All 75 compared leaves per decoder matched exactly across the next sample, metadata, metrics, model state and RNG.
- **172 tests passed** on Linux x86-64 CPU, CPython 3.11.18 and JAX 0.5.3 with `python -I -m pytest -q -W error` from the extracted source archive against the installed wheel. Both clean installations passed `uv pip check`. All 37 external test-environment packages matched the [CPU constraints](constraints-cpu.txt). The archived modules, source tests and both license notices matched the repository. No new dependencies.
- Limitations include application-controlled execution, ordinal meaning and behavior identity, finite-precision tail behavior and the existing DPPO surrogate approximations. No category-level PPO equivalence, performance, GPU, grouped-action or release claim.

## Pre-release stabilization

Based on main `f09e5d0`. [Decisions](DECISIONS.md#pre-release-stabilization) and [comparison details](UPSTREAM.md#stabilization-comparisons) distinguish corrections from the historical parity records.

- [x] Select DACER samples per transition and verify singleton, permutation and tie cases.
- [x] Stabilize DPMD weights, reject one-candidate training in DPMD and SDAC, and verify actor sensitivity to the critic with two candidates.
- [x] Validate the float32 floor for both matched DPPO interfaces. Keep the FlowRL default and decoded execution semantics.
- [x] Separate behavior noise keys for QSM and iDEM and exercise restored behavior draws.
- [x] Keep FlowRL’s DACER update schedule and QVPO sampling, ranking and entropy conventions. [D41–D44](DECISIONS.md#final-implementation-decisions) record the owner's decision and scope.

### Stabilization verification

- Before the fixes, eight focused checks failed on training counts, matched floors, target selection and exploration keys. After the corrections the first targeted run passed 59 tests and failed the old DACER loss assertion. Recomputed both expected losses with an independently corrected external FlowRL copy. The first critic loss moved from −1.0320573 to −0.53093672.
- Built both distributions from the local code and test commits. The base and test environments passed `uv pip check`. All 37 external test dependencies matched [constraints-cpu.txt](constraints-cpu.txt). The source tests, package modules and both notices matched the checkout. Base-wheel QSM and decoded DPPO examples ran without optional dependencies. No GPU or benchmark runs.
- **181 passed** on Linux x86-64 CPU with Python 3.11.18 and JAX 0.5.3 using `python -I -m pytest -q -W error` from the extracted source distribution against the clean installed wheel at `f93eec6`. This includes seeded behavior, full learner restart and the separate decoded DPPO checks. The standalone suite excludes the external pin’s known ignored-vmap-keyword warning.
- **68 focused tests passed** with warnings treated as errors after finalizing the FlowRL choices. This run covered online agents, smoke tests, imports, config and DPMD, including the new QVPO behavior-count and entropy-switch regression. Runtime modules were unchanged from the 181-test run. A fresh editable install with the DACER extra passed dependency checks. The [README collection and update example](README.md#connect-your-environment) passed on synthetic inputs against the installed base wheel.

## Deferred explicitly
DIPO/DIME and further online diffusion approaches only on request. No benchmark projects, experiment scripts, environment-specific hyperparameters, conventional baselines, training curves, execution budgets, simulator setup or benchmark results in the core. Downstream benchmark design/implementation is a separate repository/task after owner approval.

## Global acceptance checklist
- [x] Only diffusion-online agents exported, no benchmark dependencies or conventional agents.
- [x] Check the seven implementations against pinned FlowRL and document local differences. Verify rejection of unsupported action, model and solver combinations.
- [x] Model roles and backbones independently configurable. Tested the documented custom module contracts and optional Phase 6 predictors.
- [x] Continuous action coordinates and terminal versus truncation semantics documented and tested.
- [x] Shape, numerical invariant, gradient, RNG, likelihood, update, serialization and import checks performed. Phase records document observed failures and limits.
- [x] Retain source provenance, the repository MIT license and the upstream notice in both distributions. This checklist covers use from the repository. Package publication is outside this task.
- [x] Review the integration diff, update README and design documents and verify a clean working tree on integration.
