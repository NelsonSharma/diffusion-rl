# Adapted from FlowRL (c) 2022 typoverflow, MIT. See THIRD_PARTY_NOTICES.md and UPSTREAM.md.

from functools import partial
from typing import Tuple

import jax
import jax.numpy as jnp

from ._base import BaseAgent, check_array
from ._diffusion import ContinuousDDPM
from ._functional import (
    clipped_value_loss,
    compute_gae,
    make_minibatch_indices,
    normalize_advantages,
)
from ._model import Model
from .config import DecodedDPPOConfig, DPPOConfig
from .networks import _actor, _critic
from .types import Capabilities, Metric, PRNGKey, RolloutBatch


@partial(jax.jit, static_argnames=("steps", "min_logprob_std"))
def jit_compute_chain_log_probs(
    actor: ContinuousDDPM,
    obs: jnp.ndarray,
    chain: jnp.ndarray,
    steps: int,
    min_logprob_std: float,
) -> jnp.ndarray:
    """Return joint log densities in matched mode or FlowRL's clipped scores."""
    ts, bars, alphas, betas = actor.coefficients()
    matched = actor.sampling_std_floor is not None
    N = obs.shape[0]
    t_proto = jnp.ones((N, 1), dtype=jnp.float32)

    def step_fn(_, i):
        idx = steps - i
        xt, xt_1 = chain[:, idx], chain[:, idx + 1]
        eps_theta = actor(xt, t_proto * ts[i], condition=obs, training=False)
        mean, std = actor.reverse_stats(
            xt, eps_theta, i, bars, alphas, betas,
            flowrl_score_floor=None if matched else min_logprob_std,
        )
        # Joint density of a vector with independent Gaussian coordinates.
        d = xt_1.shape[-1]
        lp = -0.5 * jnp.sum(((xt_1 - mean) / std) ** 2, axis=-1)
        lp = lp - 0.5 * d * jnp.log(2 * jnp.pi) - d * jnp.log(std)
        return _, lp if matched else jnp.clip(lp, -5.0, 2.0)

    _, step_lps = jax.lax.scan(step_fn, None, jnp.arange(steps, 0, -1))
    return jnp.transpose(step_lps, (1, 0))


@partial(jax.jit, static_argnames=("steps", "min_logprob_std"))
def jit_sample_actions(
    rng: PRNGKey, actor: ContinuousDDPM, obs: jnp.ndarray,
    steps: int, min_logprob_std: float,
) -> Tuple[PRNGKey, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    B = obs.shape[0]
    rng, xT_rng = jax.random.split(rng)
    xT = jax.random.normal(xT_rng, (B, actor.x_dim))
    rng, action, history = actor.sample(rng, xT, condition=obs)
    chain = jnp.transpose(
        jnp.concatenate([history[0], action[jnp.newaxis]], axis=0), (1, 0, 2))
    step_lps = jit_compute_chain_log_probs(actor, obs, chain, steps, min_logprob_std)
    return rng, action, chain, step_lps


@partial(jax.jit, static_argnames=(
    "gamma",
    "gae_lambda",
    "gamma_denoising",
    "clip_epsilon",
    "value_loss_coef",
    "use_clipped_value_loss",
    "normalize_advantage",
    "num_epochs",
    "num_minibatches",
    "batch_size",
    "denoising_steps",
    "min_logprob_std",
))
def jit_update_dppo(
    rng: PRNGKey,
    actor: ContinuousDDPM,
    critic: Model,
    rollout: RolloutBatch,
    gamma: float,
    gae_lambda: float,
    gamma_denoising: float,
    clip_epsilon: float,
    value_loss_coef: float,
    use_clipped_value_loss: bool,
    normalize_advantage: bool,
    num_epochs: int,
    num_minibatches: int,
    batch_size: int,
    denoising_steps: int,
    min_logprob_std: float,
):
    T, B = rollout.rewards.shape[:2]
    K = denoising_steps

    value_pred = critic(rollout.obs)
    next_value_pred = critic(rollout.next_obs)
    gae_vs, gae_advantages = jax.lax.stop_gradient(compute_gae(
        terminated=rollout.terminated, truncated=rollout.truncated,
        rewards=rollout.rewards,
        values=value_pred, next_values=next_value_pred,
        gae_lambda=gae_lambda, gamma=gamma,
    ))
    if normalize_advantage:
        gae_advantages = normalize_advantages(gae_advantages)

    flat_obs = rollout.obs.reshape(T * B, -1)
    flat_chains = rollout.extras["action_chains"].reshape(T * B, K + 1, -1)
    flat_adv = gae_advantages.reshape(T * B, 1)
    flat_vs = gae_vs.reshape(T * B, 1)
    flat_old_values = value_pred.reshape(T * B, 1)

    flat_old_step_lps = jax.lax.stop_gradient(
        rollout.extras["behavior_scores"].reshape(T * B, K)
    )

    denoising_discounts = jnp.array([gamma_denoising ** (K - 1 - k) for k in range(K)])
    clip_schedule = jnp.ones((K,), dtype=jnp.float32) * clip_epsilon

    def epoch_step(carry, _):
        rng, actor, critic = carry
        rng, perm_rng = jax.random.split(rng)
        mb_indices = make_minibatch_indices(perm_rng, T * B, num_minibatches, batch_size)

        def minibatch_step(carry, indices):
            rng, actor, critic = carry
            rng, _ = jax.random.split(rng)

            mb_obs = flat_obs[indices]
            mb_chains = flat_chains[indices]
            mb_old_step_lps = flat_old_step_lps[indices]
            mb_adv = flat_adv[indices]
            mb_vs = flat_vs[indices]
            mb_old_values = flat_old_values[indices]

            def actor_loss_fn(actor_params, dropout_rng):
                diff_actor = actor.replace(state=actor.state.replace(params=actor_params))
                new_step_lps = jit_compute_chain_log_probs(
                    diff_actor, mb_obs, mb_chains, K, min_logprob_std)

                ratios = jnp.exp(new_step_lps - mb_old_step_lps)
                weighted_adv = mb_adv * denoising_discounts[jnp.newaxis, :]
                s1 = ratios * weighted_adv
                s2 = jnp.clip(ratios, 1 - clip_schedule[jnp.newaxis, :],
                               1 + clip_schedule[jnp.newaxis, :]) * weighted_adv
                loss = -jnp.mean(jnp.minimum(s1, s2))
                return loss, {
                    "loss/policy_loss": loss,
                    "misc/policy_ratio": jnp.mean(ratios),
                }

            new_actor, actor_info = actor.apply_gradient(actor_loss_fn)

            def critic_loss_fn(critic_params, dropout_rng):
                v = critic.apply({"params": critic_params},
                                 mb_obs,
                                 training=True,
                                 rngs={"dropout": dropout_rng})
                v_loss = clipped_value_loss(
                    v, mb_old_values, mb_vs, clip_epsilon, use_clipped_value_loss)
                return value_loss_coef * v_loss, {
                    "loss/value_loss": v_loss,
                    "misc/value_mean": jnp.mean(v)}

            new_critic, critic_info = critic.apply_gradient(critic_loss_fn)
            return (rng, new_actor, new_critic), {**actor_info, **critic_info}

        (rng, actor, critic), mb_metrics = jax.lax.scan(
            minibatch_step, init=(rng, actor, critic), xs=mb_indices)
        return (rng, actor, critic), mb_metrics

    (rng, actor, critic), all_metrics = jax.lax.scan(
        epoch_step, init=(rng, actor, critic), length=num_epochs)

    metrics = jax.tree.map(lambda x: x.mean(), all_metrics)
    metrics.update({
        "misc/reward_mean": rollout.rewards.mean(),
        "misc/obs_mean": flat_obs.mean(),
        "misc/obs_std": flat_obs.std(axis=0).mean(),
        "misc/advantages_mean": flat_adv.mean(),
        "misc/advantages_std": flat_adv.std(axis=0).mean(),
        "misc/returns_mean": flat_vs.mean(),
    })
    return rng, actor, critic, metrics


class DPPOAgent(BaseAgent):
    """
    Diffusion Policy Policy Optimization (DPPO)
    https://arxiv.org/abs/2409.00588
    """
    name = "DPPOAgent"
    capabilities = Capabilities(
        RolloutBatch, "scalar_v", ("action_chains", "behavior_scores", "policy_step", "matched_gaussian")
    )

    def __init__(self, obs_dim: int, act_dim: int, cfg: DPPOConfig, seed: int) -> None:
        if not isinstance(cfg, DPPOConfig):
            raise TypeError("DPPOAgent requires DPPOConfig")
        if isinstance(cfg, DecodedDPPOConfig) and self.capabilities.action_type != "discrete":
            raise TypeError("Use DecodedDPPOAgent with DecodedDPPOConfig")
        super().__init__(obs_dim, act_dim, cfg, seed)
        self.rng, actor_rng, critic_rng = jax.random.split(self.rng, 3)

        backbone_def = _actor(cfg.diffusion, act_dim)
        self.actor = ContinuousDDPM.create(
            network=backbone_def,
            rng=actor_rng,
            inputs=(jnp.ones((1, act_dim)), jnp.zeros((1, 1)), jnp.ones((1, obs_dim))),
            x_dim=act_dim,
            config=cfg.diffusion,
            sampling_std_floor=(
                cfg.diffusion.min_logprob_denoising_std
                if cfg.diffusion.transition_mode == "matched_gaussian" else None
            ),
            optimizer=cfg.actor_optimizer._build(cfg.actor_lr),
            clip_grad_norm=cfg.max_grad_norm,
        )

        critic_def = _critic(cfg)
        self.critic = Model.create(
            critic_def,
            critic_rng,
            inputs=(jnp.ones((1, obs_dim)),),
            optimizer=cfg.critic_optimizer._build(cfg.critic_lr),
            clip_grad_norm=cfg.max_grad_norm,
        )

    def validate_batch(self, rollout: RolloutBatch) -> None:
        """Check the fresh on-policy rollout on the host without changing learner state."""
        if not isinstance(rollout, self.capabilities.batch_type):
            raise TypeError("Expected RolloutBatch")
        if rollout.obs.ndim != 3:
            raise ValueError("Expected rollout observations [T,B,O]")
        T, B = rollout.obs.shape[:2]
        batch_size = T * B // self.cfg.num_minibatches
        if batch_size == 0:
            raise ValueError("Need at least one transition per minibatch")
        check_array("obs", rollout.obs, (T, B, self.obs_dim))
        check_array("next_obs", rollout.next_obs, rollout.obs.shape)
        check_array("actions", rollout.actions, (T, B, self.act_dim))
        for name in ("rewards", "terminated", "truncated"):
            check_array(name, getattr(rollout, name), (T, B, 1))
        K = self.cfg.diffusion.steps
        extras = rollout.extras
        for name in self.capabilities.required_extras:
            if name not in extras:
                raise ValueError(f"Missing {name}. Keep the metadata returned by sample_actions.")
        check_array("action_chains", extras["action_chains"], (T, B, K + 1, self.act_dim))
        check_array("behavior_scores", extras["behavior_scores"], (T, B, K))
        check_array("policy_step", extras["policy_step"], (T, B, 1), jnp.int32)
        check_array("matched_gaussian", extras["matched_gaussian"], (T, B, 1), jnp.bool_)
        if not jnp.all(extras["policy_step"] == self.actor.state.step):
            raise ValueError("Stale or mixed DPPO policy steps. Collect a fresh rollout.")
        if not jnp.all(extras["matched_gaussian"] == (self.actor.sampling_std_floor is not None)):
            raise ValueError("Rollout transition mode differs from the actor")
        if not jnp.all(jnp.isfinite(extras["behavior_scores"])):
            raise ValueError("behavior_scores must be finite")
        if not jnp.array_equal(rollout.actions, extras["action_chains"][:, :, -1]):
            raise ValueError("actions must match the sampled chain endpoints")
        for flags in (rollout.terminated, rollout.truncated):
            if not jnp.all((flags == 0) | (flags == 1)):
                raise ValueError("terminated and truncated must be binary")

    def train_step(self, rollout: RolloutBatch, step: int) -> Metric:
        """Update in place once from a fresh RolloutBatch and return scalar metrics.

        The actor must be unchanged since collection. The upstream caller's
        step argument is accepted for compatibility.
        """
        self.validate_batch(rollout)
        T, B = rollout.rewards.shape[:2]
        batch_size = T * B // self.cfg.num_minibatches
        self.rng, self.actor, self.critic, metrics = jit_update_dppo(
            self.rng,
            self.actor,
            self.critic,
            rollout,
            gamma=self.cfg.gamma,
            gae_lambda=self.cfg.gae_lambda,
            gamma_denoising=self.cfg.gamma_denoising,
            clip_epsilon=self.cfg.clip_epsilon,
            value_loss_coef=self.cfg.value_loss_coef,
            use_clipped_value_loss=self.cfg.use_clipped_value_loss,
            normalize_advantage=self.cfg.normalize_advantage,
            num_epochs=self.cfg.num_epochs,
            num_minibatches=self.cfg.num_minibatches,
            batch_size=batch_size,
            denoising_steps=self.cfg.diffusion.steps,
            min_logprob_std=self.cfg.diffusion.min_logprob_denoising_std,
        )
        return metrics

    def sample_actions(self, obs: jnp.ndarray) -> Tuple[jnp.ndarray, Metric]:
        """Draw one float32 action [B,A] per observation [B,O] and advance the RNG.

        Stack the metadata over T for RolloutBatch.extras. action_chains
        [B,K+1,A] and behavior_scores [B,K] are float32. policy_step (int32)
        and matched_gaussian (bool) have shape [B,1]. log_prob is the
        diagnostic mean over steps [B,1]. It does not give the action likelihood.
        """
        self._check_obs(obs)
        self.rng, action, chain, scores = jit_sample_actions(
            self.rng,
            self.actor,
            obs,
            self.cfg.diffusion.steps,
            self.cfg.diffusion.min_logprob_denoising_std,
        )
        shape = (obs.shape[0], 1)
        return action, {
            "log_prob": scores.mean(axis=-1, keepdims=True),
            "action_chains": chain,
            "behavior_scores": scores,
            "policy_step": jnp.full(shape, self.actor.state.step, dtype=jnp.int32),
            "matched_gaussian": jnp.full(shape, self.actor.sampling_std_floor is not None),
        }


class DecodedDPPOAgent(DPPOAgent):
    """Continuous matched DPPO with a fixed decoder for one executed category.

    act_dim is the latent width. Only the host collection and validation
    boundary changes. Training uses the original continuous chain and value.
    """

    name = "DecodedDPPOAgent"
    capabilities = Capabilities(
        RolloutBatch, "scalar_v", DPPOAgent.capabilities.required_extras + ("executed_actions",),
        action_type="discrete",
    )

    def __init__(self, obs_dim: int, act_dim: int, cfg: DecodedDPPOConfig, seed: int) -> None:
        if not isinstance(cfg, DecodedDPPOConfig):
            raise TypeError("DecodedDPPOAgent requires DecodedDPPOConfig")
        if act_dim != cfg.decoder.latent_dim:
            raise ValueError("act_dim must match the decoder's latent width")
        super().__init__(obs_dim, act_dim, cfg, seed)

    def sample_actions(self, obs: jax.Array) -> tuple[jax.Array, Metric]:
        """Draw a float32 latent [B,D] and return DPPO metadata for float32 obs [B,O].

        Execute extras["executed_actions"] (int32 [B,1]). Store the first
        result in RolloutBatch.actions and stack all metadata over time.
        Decoding consumes no additional RNG.
        """
        latent, extras = super().sample_actions(obs)
        extras["executed_actions"] = self.cfg.decoder.decode(latent)
        return latent, extras

    def validate_batch(self, rollout: RolloutBatch) -> None:
        """Check the behavior chain and the int32 [T,B,1] execution record before updating."""
        super().validate_batch(rollout)
        executed = rollout.extras["executed_actions"]
        check_array("executed_actions", executed, rollout.rewards.shape, jnp.int32)
        if not jnp.all(jnp.isfinite(rollout.extras["action_chains"])):
            raise ValueError("Decoded DPPO requires finite latent chains")
        if not jnp.array_equal(executed, self.cfg.decoder.decode(rollout.actions)):
            raise ValueError("executed_actions must match the decoded latent endpoints")
