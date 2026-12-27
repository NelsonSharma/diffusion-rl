# Adapted from FlowRL (c) 2022 typoverflow, MIT. See THIRD_PARTY_NOTICES.md and UPSTREAM.md.

from functools import partial

import jax
import jax.numpy as jnp

from ._diffusion import ContinuousDDPM
from ._model import Model, ema_update
from ._off_policy import OnlineAgent, jit_sample_actions
from .config import QSMConfig
from .types import Batch, Metric, Param, PRNGKey


@partial(jax.jit, static_argnames=("discount", "ema"))
def jit_update_qsm_critic(
    rng: PRNGKey,
    actor: ContinuousDDPM,
    critic: Model,
    critic_target: Model,
    batch: Batch,
    discount: float,
    ema: float,
) -> tuple[PRNGKey, Model, Model, Metric]:
    rng, next_xT_rng = jax.random.split(rng)
    next_xT = jax.random.normal(next_xT_rng, (*batch.next_obs.shape[:-1], actor.x_dim))
    rng, next_action, _ = actor.sample(rng, next_xT, batch.next_obs)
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
            "misc/next_action_l1": jnp.abs(next_action).mean(),
        }

    new_critic, critic_metrics = critic.apply_gradient(critic_loss_fn)

    new_critic_target = ema_update(new_critic, critic_target, ema)
    return rng, new_critic, new_critic_target, critic_metrics


@partial(jax.jit, static_argnames=("temp",))
def jit_update_qsm_actor(
    rng: PRNGKey,
    actor: ContinuousDDPM,
    critic_target: Model,
    batch: Batch,
    temp: float,
) -> tuple[PRNGKey, ContinuousDDPM, Metric]:
    a0 = batch.action
    rng, at, t, _ = actor.add_noise(rng, a0)
    _, alpha2 = actor.noise_schedule_func(t)

    q_grad_fn = jax.vmap(jax.grad(lambda a, s: critic_target(s, a).mean()))
    q_grad = q_grad_fn(at, batch.obs)
    eps_estimation = - alpha2 * q_grad / temp / (jnp.abs(q_grad).mean() + 1e-6)

    def actor_loss_fn(actor_params: Param, dropout_rng: PRNGKey) -> tuple[jnp.ndarray, Metric]:
        eps_pred = actor.apply(
            {"params": actor_params},
            at,
            t,
            condition=batch.obs,
            training=True,
            rngs={"dropout": dropout_rng},
        )
        loss = ((eps_pred - eps_estimation) ** 2).mean()
        return loss, {
            "loss/actor_loss": loss,
            "misc/eps_estimation_l1": jnp.abs(eps_estimation).mean(),
            "misc/eps_estimation_std": jnp.std(eps_estimation, axis=0).mean(),
        }

    new_actor, actor_metrics = actor.apply_gradient(actor_loss_fn)
    return rng, new_actor, actor_metrics


class QSMAgent(OnlineAgent):
    """Q-score matching using the updated target critic's action gradients."""

    name = "QSMAgent"
    config_type = QSMConfig

    def __init__(self, obs_dim: int, act_dim: int, cfg: QSMConfig, seed: int):
        if type(cfg) is not self.config_type:
            raise TypeError(f"{self.name} requires {self.config_type.__name__}")
        super().__init__(obs_dim, act_dim, cfg, seed)
        self.rng, actor_rng, critic_rng = jax.random.split(self.rng, 3)
        self._init_models(actor_rng, critic_rng)

    def _actor_step(self, batch: Batch):
        return jit_update_qsm_actor(self.rng, self.actor, self.critic_target, batch, self.cfg.temp)

    def train_step(self, batch: Batch, step: int) -> Metric:
        """Update critic, EMA target and actor in order. The caller step is unused."""
        self.validate_batch(batch)
        self.rng, self.critic, self.critic_target, critic_metrics = jit_update_qsm_critic(
            self.rng, self.actor, self.critic, self.critic_target, batch,
            discount=self.cfg.discount, ema=self.cfg.ema,
        )
        self.rng, self.actor, actor_metrics = self._actor_step(batch)
        self._n_training_steps += 1
        return {**critic_metrics, **actor_metrics}

    def sample_actions(self, obs: jax.Array, deterministic: bool = True) -> tuple[jax.Array, Metric]:
        """Rank stochastic draws or explore once. Float32 [B,O] to [B,A], advancing RNG."""
        self._check_sample(obs, deterministic)
        count = self.cfg.num_samples if deterministic else 1
        self.rng, actions = jit_sample_actions(self.rng, self.actor, self.critic, obs, count, count > 1)
        if count == 1:
            actions = actions[:, 0]
        if not deterministic:
            self.rng, noise_key = jax.random.split(self.rng)
            actions = actions + self.cfg.exploration_std * jax.random.normal(noise_key, actions.shape)
        return actions, {}
