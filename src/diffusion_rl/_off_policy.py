# Adapted from FlowRL (c) 2022 typoverflow, MIT. See THIRD_PARTY_NOTICES.md and UPSTREAM.md.

"""Shared construction and candidate ranking for off-policy diffusion actors."""

from functools import partial
from typing import Tuple

import jax
import jax.numpy as jnp
import optax

from ._base import OffPolicyAgent
from ._diffusion import ContinuousDDPM
from ._model import Model
from ._networks import Ensemblize
from .config import _OffPolicyConfig
from .networks import _actor, _critic
from .types import PRNGKey


@partial(jax.jit, static_argnames=("num_samples", "best_of_n"))
def jit_sample_actions(
    rng: PRNGKey,
    actor: ContinuousDDPM,
    critic: Model,
    obs: jnp.ndarray,
    num_samples: int,
    best_of_n: bool,
) -> Tuple[PRNGKey, jnp.ndarray]:
    B = obs.shape[0]
    rng, xT_rng = jax.random.split(rng)

    # sample
    obs_repeat = jnp.broadcast_to(obs[:, jnp.newaxis, :], (obs.shape[0], num_samples, obs.shape[-1]))
    xT = jax.random.normal(xT_rng, (*obs_repeat.shape[:-1], actor.x_dim))
    rng, actions, _ = actor.sample(rng, xT, obs_repeat)
    if best_of_n:
        qs = critic(obs_repeat, actions)
        qs = qs.min(axis=0).reshape(B, num_samples)
        best_idx = qs.argmax(axis=-1)
        actions = actions.reshape(B, num_samples, -1)[jnp.arange(B), best_idx]
    return rng, actions


class OnlineAgent(OffPolicyAgent):
    def _init_models(self, actor_rng: PRNGKey, critic_rng: PRNGKey, *, ensemble_size: int = 2,
                     gaussian: bool = False, target_actor: bool = False,
                     clip_grad_norm: float | None = None) -> None:
        cfg: _OffPolicyConfig = self.cfg
        diff = cfg.diffusion
        lr = diff.lr
        if diff.lr_decay_steps is not None:
            lr = optax.linear_schedule(diff.lr, diff.end_lr, diff.lr_decay_steps, diff.lr_decay_begin)
        obs = jnp.ones((1, self.obs_dim))
        action = jnp.ones((1, self.act_dim))
        actor_def = _actor(diff, self.act_dim)
        inputs = (action, jnp.zeros((1, 1)), obs)
        self.actor = ContinuousDDPM.create(
            actor_def, actor_rng, inputs, self.act_dim, diff, optax.adam(lr), clip_grad_norm,
        )
        if target_actor:
            self.actor_target = ContinuousDDPM.create(actor_def, actor_rng, inputs, self.act_dim, diff)
        critic_def = Ensemblize(_critic(cfg, gaussian=gaussian), ensemble_size)
        self.critic = Model.create(critic_def, critic_rng, (obs, action),
                                   optax.adam(cfg.critic_lr), clip_grad_norm)
        self.critic_target = Model.create(critic_def, critic_rng, (obs, action))
        self._n_training_steps = 0


def reverse_samples(rng: PRNGKey, actor: ContinuousDDPM, a0: jax.Array, num_reverse_samples: int):
    """Sample bounded reconstructions [R,B,A] with FlowRL's NaN fallback."""
    rng, tnormal_rng, clipped_rng = jax.random.split(rng, 3)
    rng, at, t, _ = actor.add_noise(rng, a0)
    signal, sigma = actor.noise_schedule_func(t)
    lower_bound = - 1.0 / sigma * at - signal / sigma * jnp.abs(actor.x_min)
    upper_bound = - 1.0 / sigma * at + signal / sigma * jnp.abs(actor.x_max)
    tnormal_noise = jax.random.truncated_normal(tnormal_rng, lower_bound, upper_bound, (num_reverse_samples, *at.shape))
    normal_noise = jax.random.normal(clipped_rng, (num_reverse_samples, *at.shape))
    normal_noise_clipped = jnp.clip(normal_noise, lower_bound, upper_bound)
    eps_reverse = jnp.where(jnp.isnan(tnormal_noise), normal_noise_clipped, tnormal_noise)
    proposals = 1 / signal * at + sigma / signal * eps_reverse
    return rng, at, t, signal, sigma, eps_reverse, proposals
