# Adapted from FlowRL (c) 2022 typoverflow, MIT. See THIRD_PARTY_NOTICES.md and UPSTREAM.md.

from functools import partial

import jax
import jax.numpy as jnp

from ._diffusion import ContinuousDDPM
from ._model import Model, ema_update
from ._off_policy import OnlineAgent, jit_sample_actions
from .config import QVPOConfig
from .types import Batch, Metric, Param, PRNGKey


def _best_advantage(q: jax.Array, actions: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Select one whole vector per state using the ensemble-mean score."""
    idx = jnp.argmax(q, axis=1, keepdims=True)
    best = jnp.take_along_axis(q, idx, axis=1)
    action = jnp.take_along_axis(actions, idx[..., None], axis=1).squeeze(1)
    return best, action, best - q.mean(axis=1, keepdims=True)


@partial(jax.jit, static_argnames=("discount", "ema", "entropy_num_samples", "entropy_coef", "num_behavior_samples", "num_train_samples"))
def jit_update_qvpo(
    rng: PRNGKey,
    actor: ContinuousDDPM,
    actor_target: ContinuousDDPM,
    critic: Model,
    critic_target: Model,
    running_q_mean: jnp.ndarray,
    running_q_std: jnp.ndarray,
    batch: Batch,
    discount: float,
    entropy_num_samples: int,
    num_behavior_samples: int,
    num_train_samples: int,
    ema: float,
    entropy_coef: float,
) -> tuple[PRNGKey, ContinuousDDPM, ContinuousDDPM, Model, Model, jnp.ndarray, jnp.ndarray, Metric]:

    # update critic
    rng, next_action = jit_sample_actions(
        rng,
        actor_target,
        critic_target,
        batch.next_obs,
        num_samples=num_behavior_samples,
        best_of_n=True,
    )
    q_target = critic_target(batch.next_obs, next_action)
    q_target = batch.reward + discount * (1 - batch.terminal) * q_target.min(axis=0)

    def critic_loss_fn(critic_params: Param, dropout_rng: PRNGKey) -> tuple[jnp.ndarray, Metric]:
        q = critic.apply(
            {"params": critic_params},
            batch.obs,
            batch.action,
            training=True,
            rngs={"dropout": dropout_rng},
        )
        critic_loss = ((q - q_target[jnp.newaxis, :])**2).mean()
        return critic_loss, {
            "loss/critic_loss": critic_loss,
            "misc/q_mean": q.mean(),
            "misc/reward": batch.reward.mean(),
        }

    new_critic, critic_metrics = critic.apply_gradient(critic_loss_fn)

    # update actor
    rng, action_batch = jit_sample_actions(
        rng,
        actor,
        critic,
        batch.obs,
        num_samples=num_train_samples,
        best_of_n=False,
    )
    q_batch = jax.vmap(
        critic,
        in_axes=(None, 1),
        out_axes=2,
    )(batch.obs, action_batch)
    obs_batch = batch.obs
    q_batch = q_batch.mean(axis=0).squeeze(-1)

    q_mean = q_batch.mean()
    q_std = q_batch.std()
    running_q_mean += 0.001 * (q_mean - running_q_mean)
    running_q_std += 0.001 * (q_std - running_q_std)

    q_batch, action_batch, weight = _best_advantage(q_batch, action_batch)
    if entropy_coef >= 0:
        rng, rand_rng = jax.random.split(rng)
        rand_states = batch.obs.repeat(entropy_num_samples, axis=0)
        # FlowRL draws in [0,1), including when the extra rows have zero weight.
        rand_actions = jax.random.uniform(rand_rng, (*rand_states.shape[:-1], actor.x_dim))
        rand_weight = weight.repeat(entropy_num_samples, axis=0) * entropy_coef

        action_batch = jnp.concatenate([action_batch, rand_actions], axis=0)
        obs_batch = jnp.concatenate([obs_batch, rand_states], axis=0)
        weight = jnp.concatenate([weight, rand_weight], axis=0)

    rng, at, t, eps = actor.add_noise(rng, action_batch)

    def actor_loss_fn(actor_params: Param, dropout_rng: PRNGKey) -> tuple[jnp.ndarray, Metric]:
        eps_pred = actor.apply(
            {"params": actor_params},
            at,
            t,
            condition=obs_batch,
            training=True,
            rngs={"dropout": dropout_rng},
        )
        loss = (weight * (eps_pred - eps) ** 2).mean()
        return loss, {
            "loss/actor_loss": loss,
            "misc/weights": q_batch.mean(),
            "misc/weights_std": q_batch.std(0).mean(),
            "misc/weights_max": q_batch.max(0).mean(),
            "misc/weights_min": q_batch.min(0).mean(),
            "misc/batch_action_std": action_batch.std(axis=1).mean(),
        }
    new_actor, actor_metrics = actor.apply_gradient(actor_loss_fn)

    new_actor_target = ema_update(new_actor, actor_target, ema)
    new_critic_target = ema_update(new_critic, critic_target, ema)

    return rng, new_actor, new_actor_target, new_critic, new_critic_target, running_q_mean, running_q_std, {
        **critic_metrics,
        **actor_metrics,
        "misc/running_q_mean": running_q_mean[0],
        "misc/running_q_std": running_q_std[0],
    }


class QVPOAgent(OnlineAgent):
    """Q-weighted variational policy optimization with EMA actor and critics."""

    name = "QVPOAgent"
    _state_fields = OnlineAgent._state_fields + ("actor_target", "running_q_mean", "running_q_std")

    def __init__(self, obs_dim: int, act_dim: int, cfg: QVPOConfig, seed: int):
        if not isinstance(cfg, QVPOConfig):
            raise TypeError("QVPOAgent requires QVPOConfig")
        super().__init__(obs_dim, act_dim, cfg, seed)
        self.rng, actor_rng, critic_rng = jax.random.split(self.rng, 3)
        self._init_models(actor_rng, critic_rng, target_actor=True, clip_grad_norm=cfg.clip_grad_norm)
        self.running_q_mean = jnp.ones((1,), dtype=jnp.float32)
        self.running_q_std = jnp.ones((1,), dtype=jnp.float32)

    def train_step(self, batch: Batch, step: int) -> Metric:
        """Update from one external transition batch. The caller step is unused."""
        self.validate_batch(batch)
        (self.rng, self.actor, self.actor_target, self.critic, self.critic_target,
         self.running_q_mean, self.running_q_std, metrics) = jit_update_qvpo(
            self.rng, self.actor, self.actor_target, self.critic, self.critic_target,
            self.running_q_mean, self.running_q_std, batch,
            discount=self.cfg.discount, entropy_num_samples=self.cfg.entropy_num_samples,
            num_behavior_samples=self.cfg.num_behavior_samples,
            num_train_samples=self.cfg.num_train_samples,
            ema=self.cfg.ema, entropy_coef=self.cfg.entropy_coef,
        )
        self._n_training_steps += 1
        return metrics

    def sample_actions(self, obs: jax.Array, deterministic: bool = True) -> tuple[jax.Array, Metric]:
        """Advance RNG for float32 [B,O] input. Rank evaluation draws or sample one [B,A]."""
        self._check_sample(obs, deterministic)
        count = self.cfg.num_evaluate_samples if deterministic else 1
        self.rng, actions = jit_sample_actions(self.rng, self.actor, self.critic, obs, count, deterministic)
        return (actions if deterministic else actions[:, 0]), {}
