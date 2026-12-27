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
- D10: GitHub is authoritative; branch/PR iteration, docs updated with changes. No need for chat history or transfer of code during routine work.

## Phase 1 decisions

- D11. Use the working distribution name `diffusion-rl` and Python import `diffusion_rl`. Keep the repository MIT license as supplied and carry the FlowRL MIT notice separately. The public review branch is authorized. Merging and releasing remain separate decisions.
- D12. Limit the initial package to the upstream MLP and continuous DDPM paths of DPMD and DPPO. Config dataclasses expose the settings used by those paths. The tested CPU versions are recorded in `constraints-cpu.txt`. Accelerator testing is deferred.
- D13. Preserve the upstream DPPO chain scores, constant clipping and timeout approximation for the Phase 1 baseline. D16–D17 supersede these rules. Preserve DPMD's stochastic best-of-N ranking and apply the owner-approved shape fix for one candidate. See [ALGORITHMS.md](ALGORITHMS.md#continuous-diffusion-and-dppo).
- D14. Use external transition and rollout batches, derive DPPO minibatch size from rollout axes and leave behavior-policy identity with the caller. Omit the upstream partial checkpoint interface until full resumption can be addressed.

## Phase 2 decisions

- D15. Retain FlowRL’s finite-particle DPMD weighting, KL temperature objective and update schedules. See the [source comparison](UPSTREAM.md#phase-2-comparisons) and D37 for numerical stabilization.
- D16. Keep `flowrl` as the default DPPO transition mode. Its clipped scores are approximate. The owner approved the optional `matched_gaussian` mode. Use a shared clean-action estimate, mean and sampling/scoring floor on every transition, with a stochastic final step and unclamped joint Gaussian log density. Keep the same PPO surrogate. No other solver or prediction type is enabled.
- D17. Supersede the DPPO timeout and behavior rules of D13–D14 with owner approval. Require collection-time per-step scores and preserve them across epochs. Require matching actor step, mode and sampled endpoint. Bootstrap timeouts from the supplied final observation. Cut the trace on either boundary and give true termination priority. This changes the required rollout metadata for both modes.
- D18. Keep the Phase 1 host interface and external data ownership. Validate supported config fields and batch contracts before numerical updates. The caller retains responsibility for using one learner and supplying actual final observations. The step and mode markers cannot identify arbitrary external parameter substitutions.

## Phase 3 decisions

- D19. Retain the Phase 2 constructors, MLP defaults and explicit model RNGs. Add keyword-only role options. An explicit predictor or critic backbone replaces the corresponding pair of MLP settings. Supplying both is an error. Independent condition and time encoders, fusion and scalar heads preserve the epsilon, twin-Q and V contracts. Custom modules may use zero-argument factories. See [model configuration](DESIGN.md#model-configuration).
- D20. Guard the existing parameter-only TrainState boundary against silent loss of custom variables. Reject unsupported collections and require trainable parameters in each complete model. DPMD training and critic updates may use dropout. DPPO actor sampling and scoring both run in inference mode. Supporting mutable collections would require explicit rules for training, inference, reference and target state.
- D21. Make FlowRL schedule coefficients, grid exponent and valid time intervals configurable. Both agents use the same DDPM primitives. DPMD defaults to cosine with optional linear scheduling. Preserve uniform forward training times and constant DPPO ratio clipping. Keep inert clip base/rate fields absent.
- D22. Retain D17–D18 external batch ownership. Expose class-level capabilities and the existing host validations via `validate_batch`. DPMD can reuse off-policy transitions. DPPO requires one ordered rollout per update from the current actor. No environment collector or storage dependency.

## Phase 4 decisions

- D23. Share `OffPolicyDiffusionConfig`, off-policy batch checks, model construction and candidate ranking. The five new agents retain external `Batch` ownership and the established constructor and host update interface. Only the verified continuous DDPM epsilon path is included. Keep Adam, individual target rules and internal counters.
- D24. Follow the [pinned update contracts](ALGORITHMS.md#phase-4-update-contracts) where reference implementations differ. Keep QVPO’s single working advantage transform, augmentation distribution, diagnostic moments and distinct sample counts. Preserve full [B,A] actions through the existing ranking helper. Keep running values in their upstream shape and present scalar diagnostics. QSM and iDEM currently retain FlowRL's public exploration key reuse for source comparison.
- D25. Use the QSM critic step for iDEM and SDAC. QSM and iDEM use updated target critics for the actor. SDAC uses the original online ensemble. For iDEM differentiate the pairwise minimum of two scalar predictions. This expresses the same function as the pin and preserves the gradient when both branches are identical on the tested JAX CPU version.
- D26. Require two Gaussian critics for DACER, preserve its distributional loss and running scale, and make scikit-learn an optional runtime extra. Use the pinned sampling, clipping and alpha schedule. Keep the initial extraction's [batch-dependent target draw](ALGORITHMS.md#dacer) explicitly marked for review. The authors' per-transition choice would change the critic update. No such change is approved here.

## Phase 5 decisions

- D27. Preserve the Optax Adam defaults, starting rates, clipping order and existing actor decay settings. Add independent moment, epsilon and optional linear schedule settings per trainable role. Advance each schedule on actual optimizer updates. Reject duplicate schedules and unsupported optimizer types.
- D28. Keep affine conversion explicit at the application boundary. Validate physical bounds separately from clean-estimate clipping. Preserve raw DPPO endpoints, chains and scores. No implicit changes to losses, exploration or sampling.
- D29. Supersede the checkpoint deferral in D14. Store complete learner snapshots with versioned Flax MessagePack, the pinned revision and typed configs. Rebuild static functions locally. Custom modules and factories require caller-supplied identifiers and definitions. External data and RNGs remain caller-owned. See [restart requirements](DESIGN.md#learner-checkpoints).
- D30. Keep the existing development distribution and CPU constraints. Verify the installed dependency closure and test the wheel from the extracted source distribution. Keep DACER's extra optional and accelerators outside the CPU requirements. A release requires separate approval.

## Phase 6 decisions

- D31. Add [conditional 1D U-Net and transformer specs](DESIGN.md#conditional-vector-denoisers) only in the epsilon predictor role. Feed each the noisy action and an independent context. Reuse the existing time, observation and custom fusion interfaces. Keep the original single-input path for previously supported predictors.
- D32. Partition the action vector into adjacent, equal patches. Preserve every leading axis independently. Require exact divisibility, restore odd spatial lengths against U-Net skips and remove the optional transformer context token before projecting back to A coordinates. This defines a fixed vector model with an ordering assumption.
- D33. Extend the schema 1 allowlist with the two new spec types. Existing config fields and parameter paths stay intact. Reuse the off-policy dropout streams and reject stochastic DPPO actors. No new dependency, action space, solver or training rule.

## Phase 7 decisions

- D34. Limit discrete execution to the opt-in `DecodedDPPOAgent` with the existing `matched_gaussian` transition law. Its positive variance and matching conditional scores include the last step. The [derivation](ALGORITHMS.md#phase-7-derivation-for-decoded-dppo) preserves the latent DPPO surrogate and state-only critic. The FlowRL default continues to be available for continuous DPPO.
- D35. Use a fixed lowest-index argmax for unordered categories and explicit scalar thresholds for naturally ordered ranks. Decode the raw endpoint once for execution. Retain the float32 endpoint, chain and frozen transition scores alongside the separate int32 execution record. Reject inconsistent records before updates. Save the decoder and configuration in schema 1 under distinct types.
- D36. Leave all six off-policy algorithms continuous-only. DPMD and QVPO would need additional justification of critic and regularizer semantics. The other four face gradient or energy-measure issues. See [the assessment](ALGORITHMS.md#why-the-other-agents-remain-continuous). No discrete diffusion or surrogate gradients.

## Pre-release stabilization

- D37. Preserve the DPMD exponential tilt using a per-state maximum shift before temperature scaling and softmax. DPMD and SDAC require two or more training candidates for critic-dependent weighting. Single-candidate evaluation and the iDEM action gradient remain supported.
- D38. Share the positive normal float32 floor check across both matched DPPO interfaces. D16 and D17 still govern sampling, scoring and rollout behavior.
- D39. Supersede the exploration key reuse in D24. QSM and iDEM split off an independent noise key after a public behavior draw. Same-version checkpoints include the advanced key.
- D40. Supersede D26’s batch-dependent draw. Select the sampled return per transition using the same lower-mean critic as the backup, with ties assigned to the second critic.

## Final implementation decisions

- D41. The owner selected the pinned FlowRL source as the reference for all seven methods. Use source comparisons, numerical invariants and integration tests for acceptance. Keep the approved DPPO paths, decoded execution and D37–D40 corrections.
- D42. Retain DACER’s shared running scale, pre-exploration actor objective, post-actor entropy estimate and critic target EMA on every update. Preserve the separate actor and alpha periods and the per-transition sample correction.
- D43. Retain QVPO’s mean-Q training ranking, best-candidate advantage, minimum-Q backup ranking and single public behavior draw. Preserve the backup count named `num_behavior_samples`. Use [0,1) uniform augmentation for nonnegative coefficients. Negative coefficients disable it. See [controlled checks](UPSTREAM.md#flowrl-behavior-checks).
- D44. Use the existing `diffusion-rl` development package, `diffusion_rl` import, MIT license, upstream notices and tested CPU constraints for direct repository use. The owner authorized integration on main. Distribution publication is a separate operation.

## Scope boundaries

- CPU Python 3.11 is the verified setup. Accelerator execution and other interpreter versions are unverified. Default DPPO scores retain FlowRL’s approximation.
- Additional sampler and prediction combinations require independent validation. Phase 2 covers only DDPM epsilon prediction.
- Flax modules must use parameter-only state. Mutable collections are unsupported.
- Extending discrete execution beyond the two fixed DPPO maps, including grouped or learned decoding, requires separate justification, owner approval and tests.
- Any benchmark projects, environment selections, metrics and comparison baselines belong to later separate work, not the core plan.

[ROADMAP.md](ROADMAP.md) separates implementation, verification and owner acceptance.
