# Upstream inspection and selective reuse

## Provenance
- Repository: https://github.com/typoverflow/flow-rl
- Pinned revision audited in planning: bae22f4cad3f9ce0a220aceb877b0e979de89808 (master commit returned by GitHub, committer timestamp 2026-06-08T04:14:46Z).
- Tree/view: https://github.com/typoverflow/flow-rl/tree/bae22f4cad3f9ce0a220aceb877b0e979de89808
- Paper: https://arxiv.org/abs/2603.27450
- License: MIT, copyright (c) 2022 typoverflow. Full exact notice in THIRD_PARTY_NOTICES.md. Check source headers and transitive third-party notices before import. Keep attribution and record the original paths plus modifications.
- Phase 1 fetched the exact commit by SHA over Git HTTPS, checked out detached HEAD, verified a clean checkout and ran `git fsck --full`. The root tree is `6624db395c50dd32a0d121029b8ddf6ae7fc307d` (242 tracked files). The committer time matches the pin. The upstream package identifies itself as 0.2.0.

## Stabilization comparisons

The Phase 2 and Phase 4 records below describe the original extraction. For this pass the baseline was `f09e5d0`. Reused the same external CPU fixtures, JAX 0.5.3 and FlowRL pin. No additional third-party code or dependencies were incorporated.

- **DPMD.** Centering Q before temperature scaling preserved the three-update comparison within 5.97e-8 maximum absolute error across metrics and state. With two equal float32 Qs of 1e8 at unit temperature the old calculation returned [1,1] before particle-count scaling. The corrected probabilities are [0.5,0.5].
- **DPPO.** The default comparison gave maximum differences of 5.97e-8 in metrics and 2.99e-8 in state. The matched mode previously accepted a floor of 1e-50, producing NaN final-step scores on all four test observations. The config now rejects floors outside the normal positive float32 range before sampling.
- **SDAC and DPMD.** Replacing the online critic with a zero critic while fixing the actor and draws left the entire actor state identical with one proposal or particle. Two candidates produced distinct optimizer states in both synthetic cases. Single-candidate training is rejected for those two methods.
- **QSM and iDEM.** Only public exploration consumes an extra split. The [key tests](tests/test_online.py) reconstruct the action and retained key independently. A behavior draw changes subsequent fixed-seed draws relative to the pin.
- **DACER.** In a separate copy of the pin, moved the comparison in `agent/online/dacer.py` line 90 before the minimum reduction on line 89, following the [authors’ selection](https://github.com/happy-yan/DACER-Diffusion-with-Online-RL/blob/9f22f29fa91b1bed8ee07177a51598d6bd413cb5/relax/algorithm/dacer.py#L82-L89). With only this correction the first two reference critic losses changed from −1.0320573 and 1.5238619 to −0.53093672 and 1.52398884. The isolated selection fix matched this corrected reference exactly for evaluation actions, shared metrics and learner state across both updates.

- **Other replay checks.** The installed wheel at the isolated target-selection correction (commit `f93eec6`) matched the original pin exactly in the two-update QSM, iDEM, SDAC and QVPO fixtures for initial arrays, evaluation actions, shared metrics and numerical learner state. The fixtures begin with an evaluation draw. The new QSM and iDEM exploration path is tested separately.

### Author implementation differences

- The DACER [author update](https://github.com/happy-yan/DACER-Diffusion-with-Online-RL/blob/9f22f29fa91b1bed8ee07177a51598d6bd413cb5/relax/algorithm/dacer.py#L99-L185) uses per-critic scales initialized from current predictions, estimates entropy before updating the actor, evaluates the actor objective on [noisy clipped actions](https://github.com/happy-yan/DACER-Diffusion-with-Online-RL/blob/9f22f29fa91b1bed8ee07177a51598d6bd413cb5/relax/network/dacer.py#L34-L43) and delays the target update with the actor. FlowRL uses one lagged scale, post-update entropy, an unperturbed actor objective and a target update on each critic step.
- The QVPO [author scalar variant](https://github.com/wadx2019/qvpo/blob/7f9d9b31274014f6c6d409371874e79733bee26e/agent/qvpo.py#L181-L342) uses minimum twin Q for ranking, clamps candidates, separates target and interaction counts and samples uniform actions on [−1,1] only at positive entropy coefficients. The pin ranks actor training candidates by mean Q, uses one behavior draw, applies its behavior count to the backup and augments on [0,1) even at zero weight. The author repository also has other critic and weight variants outside this project.

For a separate check on the original QVPO path, used the Phase 4 seed and batch, one behavior call before training and zero entropy coefficient. Changing `num_behavior_samples` from one to five left all behavior actions identical but changed critic loss from 0.81242305 to 1.0749766. With one candidate, switching the coefficient from zero to −1 changed actor loss from 0.066265434 to 0.4949781 and the retained RNG. Zero adds ten rows per observation, changes the denominator and draws new noise. These values document the distinction between zero and disabled augmentation.

## Phase 7 decoded DPPO

The [decoder derivation](ALGORITHMS.md#phase-7-derivation-for-decoded-dppo), deterministic maps and execution validation are local additions. Rechecked the pinned [FlowRL DPPO source](https://github.com/typoverflow/flow-rl/blob/bae22f4cad3f9ce0a220aceb877b0e979de89808/flowrl/agent/online/dppo.py#L125-L205) (blob `8f299f0f8ccf6eddc987665ccd8bfeffa10f4d6a`) and the [authors' surrogate](https://github.com/irom-princeton/dppo/blob/cc7234ad7ff39a8f32de3af903606723a16f0648/model/diffusion/diffusion_ppo.py#L84-L161). Both use denoising transitions and state values. The authors clamp and average coordinate scores. FlowRL has an approximate final score. Neither source establishes the decoder extension.

Phase 7 relies on the [Phase 2 matched sampler and scoring rules](#phase-2-comparisons). The new interface calls the existing continuous DPPO sampler, stores its scores and verifies the decoded execution on the host. The same update kernel consumes latent chain pairs, recorded behavior scores, outcomes and observations. The equivalence reference in [the new tests](tests/test_decoded_dppo.py) is the local matched DPPO implementation. The original FlowRL regression cases remain separate.

Rechecked the pinned DPMD and QVPO agent blobs `9485263a7f06b1d3d7fc4c4d4ecf381cf6d4b10c` and `129950f68c086a6ad2eb64f6a14d2b2d3e516861` against the [DPMD author update](https://github.com/mahaitongdae/diffusion_policy_online_rl/blob/a50cf41167b8d1ce89487f00684ac4d4691b090d/relax/algorithm/dpmd.py#L110-L151) and [QVPO author update](https://github.com/wadx2019/qvpo/blob/7f9d9b31274014f6c6d409371874e79733bee26e/agent/qvpo.py#L256-L304). The DPMD author version uses a continuous noise entropy approximation. The QVPO author version augments with uniform continuous actions. Neither resolves the [category-level assumptions](ALGORITHMS.md#why-the-other-agents-remain-continuous). No new source extraction, dependency or license change.

## Phase 6 predictor extensions

Rechecked the pinned [DDPM backbone](https://github.com/typoverflow/flow-rl/blob/bae22f4cad3f9ce0a220aceb877b0e979de89808/flowrl/flow/ddpm.py#L70-L96) in `flowrl/flow/ddpm.py` (blob `715f8770dce2d47e93cde746137fbe162a9fdb99`) and the `flowrl/module` inventory. The pin embeds time and observations, concatenates them with the noisy action and applies the injected noise predictor. Neither requested architecture is in that inventory.

The [conditional predictors](src/diffusion_rl/_denoisers.py) are local Linen implementations. No additional upstream code or weights were copied. They reuse the existing activation helper, embedding and projection paths and receive the action separately from the conditioning features. The existing MLP, residual, Simba, BroNet and custom predictor paths still receive a single fused tensor. The existing FlowRL notice and dependencies remain unchanged.

The new predictors supply epsilon to the same continuous DDPM. No change to scoring, probability laws, clipping, critic heads, losses or update schedules. [Phase 6 checks](ROADMAP.md#phase-6-verification-record) test the new contracts and existing source fixtures. The optional models have no pinned FlowRL counterpart for direct numerical parity.

## Phase 5 state and configuration

Rechecked the clean pin above and [FlowRL's base agent](https://github.com/typoverflow/flow-rl/blob/bae22f4cad3f9ce0a220aceb877b0e979de89808/flowrl/agent/base.py#L112-L146) (blob `74e25dbd309a4f2462e92f4f18d920fe130298c6`). Its Orbax path saves selected model TrainStates and rebuilds their optimizer trees. It omits agent and model RNG streams, non-model counters and running statistics needed here. The local [checkpoint module](src/diffusion_rl/_checkpoint.py) uses Flax serialization with explicit state fields and config reconstruction. It has its own schema and no FlowRL file compatibility.

[Action conversion](src/diffusion_rl/actions.py), per-role Adam options and the restart tests are local additions. The common optimizer builder preserves the original learning rates, constant or linear actor schedule and gradient clipping order by default. No changes to DDPM transitions, objective functions or target rules. The tested CPU requirements and both license notices remain unchanged. See [Phase 5 verification](ROADMAP.md#phase-5-verification-record).

## Phase 4 source manifest

Rechecked the clean pinned FlowRL checkout. The table lists Git blob IDs under `flowrl/agent/online/` and `flowrl/config/online/algo/` respectively. Each row uses the same filename in both directories. The extracted updates live in `src/diffusion_rl/` and the validated dataclasses in `config.py`.

| File | Agent blob | Config blob |
|---|---|---|
| dacer.py | `2c6ad7783ced5ffc4b084a416744e27405985a57` | `22b7d83029768ae475d359eebb7299f440d45e1f` |
| qvpo.py | `129950f68c086a6ad2eb64f6a14d2b2d3e516861` | `0796446c2064c1e6cf572f8f90bfdf0fec3d0504` |
| qsm.py | `445b0a03d3b811e8b487384124389890fcd53af2` | `bcb613b520dae19ade1fc6f5db9b9b7a0a1e3c25` |
| sdac.py | `e999ee0c62969befddc83de519d8111810676b35` | `e071c8d38f9e1b9918998b67a9d323b59a897a1b` |
| idem.py | `9bd1f080c639d0cb861ef516902af19c3b12fa23` | `e3a9f1ca552a74a9e814318088c49fbf85f454cb` |

- Retain the [FlowRL MIT notice](THIRD_PARTY_NOTICES.md). Extract GaussianCritic from `flowrl/module/critic.py` (`913ffe299f001f824352fe344ee439a1ed188659`) and the initialized TunableCoefficient path from `flowrl/module/misc.py` (`86c856b023672aa1d82cce0053d56faf47c6a2d2`). The Gaussian head accepts a custom raw projection. Reuse the [previously audited](#phase-1-source-manifest) DDPM training path with explicit dropout keys and a replaced actor parameter tree for DACER gradients.
- `_off_policy.py` shares model setup, DPMD candidate ranking and the bounded SDAC/iDEM proposal. `_base.py` shares the existing transition checks. The QSM Bellman step is also used by iDEM and SDAC. SDAC uses the previous online critic for its actor and gains the shared next-action diagnostic. All five use the existing model registry, Adam, EMA and external Batch. No upstream config loader, simulator, replay implementation or other agent is imported.
- Only DACER needs scikit-learn. The optional `dacer` and test extras pin FlowRL's 1.6.1. The mixture import is local to the host estimator. Scikit-learn and the added CPU constraints for joblib, threadpoolctl and cloudpickle use BSD-3-Clause licenses. NumPy and SciPy were already present. These dependencies are installed separately, with no vendored source.

### Phase 4 cross-checks

Compared all five agent sources byte-for-byte against the pin before using the external export described in [Phase 2](#phase-2-comparisons). The [CPU replay](tests/test_online.py) specifies the input arrays, settings, seed and selected expected values. For upstream use `backbone_cls="mlp"`, `solver="ddpm"` and `next_action=None`. Compare model parameters, optimizer slots and steps, RNGs, targets, running values, actions and shared diagnostics. The independent references below were inspected for mathematical differences only. No code from them was incorporated. Full papers were available from PMLR for QSM, SDAC and iDEM. Direct arXiv and NeurIPS access returned HTTP 403. For DACER and QVPO the checks are limited to paper abstracts, original authors’ implementations and, for QVPO, the authors’ slides.

- **DACER.** [Wang et al.](https://doi.org/10.48550/arXiv.2405.15177) describe Gaussian-mixture entropy estimation and adaptive additive noise. [Author code, lines 82–115](https://github.com/happy-yan/DACER-Diffusion-with-Online-RL/blob/9f22f29fa91b1bed8ee07177a51598d6bd413cb5/relax/algorithm/dacer.py#L82-L115) pairs each lower mean with its own sample, updates per-critic running scales and bounds the sampled backup. FlowRL uses one running scale initialized to 1, updates it after fitting and has a [target selection discrepancy](ALGORITHMS.md#dacer).
- **QVPO.** [Ding et al.](https://doi.org/10.48550/arXiv.2405.16173) and their [slides](https://github.com/wadx2019/qvpo/blob/7f9d9b31274014f6c6d409371874e79733bee26e/asset/qvpo_slides.pdf) motivate nonnegative weighting, entropy augmentation and action selection. The [author implementation](https://github.com/wadx2019/qvpo/blob/7f9d9b31274014f6c6d409371874e79733bee26e/agent/qvpo.py#L256-L304) offers multiple transforms and uniform actions on [-1,1] for positive entropy coefficients. FlowRL implements only best-candidate advantage, augments on [0,1) even at zero coefficient and keeps running statistics for diagnostics.
- **QSM.** [Psenka et al., Algorithm 1](https://raw.githubusercontent.com/mlresearch/v235/main/assets/psenka24a/psenka24a.pdf#page=6) use a minimum target backup and match the policy score to the action gradient. The [author learner](https://github.com/escontra/score_matching_rl/blob/2e77893f7f55fa4f124432b4cc78c02573c02c34/jaxrl5/agents/score_matching/score_matching_learner.py#L263-L281) matches epsilon to negative scaled mean online critic gradients on noisy actions. FlowRL uses updated EMA critics, continuous time, noise scaling and batch gradient normalization.
- **SDAC.** [Ma et al., Algorithm 2](https://raw.githubusercontent.com/mlresearch/v267/main/assets/ma25d/ma25d.pdf#page=16) describe reverse sampling, normalized exponential Q weights, soft policy evaluation and coefficient adaptation. The [authors' code](https://github.com/mahaitongdae/diffusion_policy_online_rl/blob/a50cf41167b8d1ce89487f00684ac4d4691b090d/relax/algorithm/sdac.py#L129-L170) noises fresh policy actions and clips reconstructions. FlowRL noises replay actions, truncates the proposal, uses a fixed temperature and omits an explicit entropy bonus from the backup.
- **iDEM.** [Akhound-Sadegh et al., Eq. 8](https://raw.githubusercontent.com/mlresearch/v235/main/assets/akhound-sadegh24a/akhound-sadegh24a.pdf#page=4) estimate the score of a smoothed Boltzmann density by differentiating a log sum of exponentials of negative energies. Their [estimator](https://github.com/jarridrb/DEM/blob/8e9531987b0bfe4e770d5009c10a56b8434c0f0a/dem/models/components/score_estimator.py#L22-L61) differentiates a log mean of exponentiated log rewards over noisy proposals. The QSM critic, truncated reconstruction and normalized Q-gradient target are FlowRL's online adaptation.

## Phase 3 model audit

Rechecked the clean FlowRL pin above. These sources use the same MIT notice. The model files use Linen, JAX, local types and initialization helpers. No runtime dependency on FlowRL or new package is needed.

| Source | Git blob | Reuse and changes |
|---|---|---|
| `flowrl/module/mlp.py` | `f447c358f005c555ea3bdd5d88b7571bb86e2c38` | Retain MLP. Extract ResidualLinear and ResidualMLP into `_residual.py`, including shortcut projection, pre-normalization and dropout order. |
| `flowrl/module/simba.py` | `d5d3344b97d1ca27a23685275e4758bc7e53581a` | SimbaBlock and Simba in `_residual.py`. Use the equivalent Linen He initializer directly. |
| `flowrl/module/bronet.py` | `1a03151712d8aadd6542ed6bd6d456c3645149aa` | BronetBlock and BroNet in `_residual.py`. Accept the common training flag. The layers have no stochastic path. |
| `flowrl/module/time_embedding.py` | `fb89df8c752b5eaa62b5b2d9a0c6e81a43cc1dd7` | Add PositionalEmbedding beside LearnableFourierEmbedding in `_networks.py`. Both accept the common training flag. Require at least two frequency pairs for positional to avoid division by zero. |

The [Phase 1 manifest](#phase-1-source-manifest) identifies the other reused components. The registry in `networks.py` validates equal widths for both Simba and BroNet instead of upstream assertions. The DDPM wrapper keeps the original compact time MLP and concatenation order by default. Scalar critics retain the original dense projection. DPMD passes the training flag positionally inside the lifted vmap to support independent dropout. Unsupported variable collections must reach the model boundary for validation. No parameter initialization path changed for the default agents.

**Live settings.** The pin hardcodes DPMD cosine, both condition MLPs, empty schedule overrides and the grid exponent. Phase 3 passes independent model specs, schedule coefficients, endpoints and exponent through the existing primitives. DPMD linear is an explicit extension using the same continuous schedule as DPPO. The reverse grid feeds both DPPO sampling and scoring. The grid exponent never changes the uniform forward training draw. Bounds apply only when clean-estimate clipping is enabled. The optimizer decay options still require a decay duration. The caller's `step` argument remains compatibility-only. Upstream DPPO lines 148–153 leave the base/rate expression commented out, so only constant `clip_epsilon` is available. No new solver, objective or likelihood rule.

**Controlled comparison.** Compared the unmodified pinned network files to local modules using seed 33, float32 inputs `arange(24).reshape(2,3,4)/24`, ReLU, widths (5,7) for MLP and residual and (5,5) for Simba and BroNet, with and without output width 2. Also tested both width-6 time embeddings on ones [2,3,1]. Parameter trees, outputs and gradients of summed outputs with respect to parameters and inputs agreed exactly on CPU. These direct comparisons used the external source export described below. The repository tests run independently of it.

## Phase 2 comparisons

### Controlled CPU comparison

The reference was the pinned FlowRL tree above. A separate source export disabled eager imports in the online agent and online/offline config initializers, removed unused OmegaConf imports in the two base config files and omitted the unused GaussianActor import in `ppo.py`. No agent or helper computation was edited there. FlowRL emitted its known ignored-vmap-keyword warning. The local package and tests do not depend on that checkout.

To reproduce the inputs, see [the CPU fixtures](tests/conftest.py), [DPMD assertions](tests/test_dpmd.py) and [DPPO assertions](tests/test_dppo.py). Both agents used seed 0, four observations of width four, action width two, hidden widths (8,), Fourier width four and the same initialization and sampling keys. For upstream, set the top-level backbone to `mlp`, use the fixture settings, and pass `next_action=None` for DPMD. For DPPO set both rollout dimensions to 2 and supply the upstream inactive clip base/rate 0.001 and 3. The DPPO comparison used four denoising steps, two epochs, two minibatches, default FlowRL scores, and no timeouts.

- A side-by-side run compared every numerical leaf of the initial model states, sampled actions, shared sampling metadata, metrics, learner RNG, dropout keys, optimizer steps, slots and parameters, including target/reference models and temperature where applicable.
- Initialization and sampling matched exactly. Across three DPMD updates on the same batch the maximum absolute difference was zero. For one DPPO rollout the maximum absolute differences were 5.96e-8 for metrics and 2.98e-8 for state. Phase 1 rescoring had matched exactly on this case. The new code uses saved collection scores. The tests retain selected reference outputs with float32 tolerances, independently of FlowRL.
- These comparisons cover the stated examples only. The matched mode and corrected timeout rule intentionally depart from the pin. Tests reconstruct the transition equations from the schedule and random draws and check GAE with known values. See [the transition table](ALGORITHMS.md#continuous-diffusion-and-dppo).

### Papers and author implementations

The paper checks used full-text readings of the cited PDFs. The author code was inspected separately. No code was copied from these two repositories or executed for numerical comparison.

**DPMD.** [Ma et al., ICML 2025](https://arxiv.org/abs/2502.00361), §2.1 Eqs. 1–2 and §4.1.1 Eq. 13 derive an exponential Q tilt of a reference policy and reweighted denoising score matching. Eq. 16 discusses best-of-M selection. Appendix C.1.1 Eq. 28 uses a Bellman target without a policy entropy term. FlowRL preserves these broad mechanisms. The paper's practical Algorithm 1 uses running Q statistics. FlowRL instead normalizes finite particle weights per state, caps squared epsilon error, uses twin critics, periodically copies the reference and fits temperature using a target KL and particle entropy. These are implementation choices.

The [authors' DPMD implementation at a50cf41](https://github.com/mahaitongdae/diffusion_policy_online_rl/blob/a50cf41167b8d1ce89487f00684ac4d4691b090d/relax/algorithm/dpmd.py) uses next-state policy samples, scaled rewards, clipped Q-based exponential weights with running statistics, and delayed updates including a Gaussian exploration entropy approximation. Its `relax/utils/diffusion.py` uses a weighted squared-error loss. The extraction retains the pinned FlowRL computations. It does not reproduce the authors' complete training procedure.

**DPPO.** [Ren et al., ICLR 2025](https://doi.org/10.48550/arXiv.2409.00588), Eqs. 3.3 and 4.1, §§4.2–4.3 and Appendix B describe Gaussian reverse transitions, old-policy ratios at each step, a state-only baseline and denoising discounts. The paper allows distinct exploration and probability floors. The opt-in mode uses one shared floor so the sampled transition and scored Gaussian agree. This choice and the explicit timeout mask are local decisions. The paper does not prescribe this exact timeout handling.

The [authors' DPPO code at cc7234a](https://github.com/irom-princeton/dppo/tree/cc7234ad7ff39a8f32de3af903606723a16f0648/model/diffusion) uses a shared mean, separate std floors and stochastic DDPM training steps in `diffusion_vpg.py`. It also clips random draws and can clamp final actions. In `diffusion_ppo.py` it clips coordinate scores before averaging them, applies advantage quantiles and varies the PPO clip by denoising index. The package uses single action vectors and constant ratio clipping. The FlowRL default clamps the coordinate sum. The matched mode uses the full uncensored joint Gaussian log density. Neither mode adds action chunks, pretraining, noise truncation or an output clamp.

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
