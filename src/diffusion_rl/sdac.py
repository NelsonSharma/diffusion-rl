# Adapted from FlowRL (c) 2022 typoverflow, MIT. See THIRD_PARTY_NOTICES.md and UPSTREAM.md.

from functools import partial

import jax
import jax.numpy as jnp

from ._diffusion import ContinuousDDPM
from ._model import Model
from ._off_policy import OnlineAgent, jit_sample_actions, reverse_samples
from .qsm import jit_update_qsm_critic
from .config import SDACConfig
from .types import Batch, Capabilities, Metric, Param, PRNGKey


@partial(jax.jit, static_argnames=("num_reverse_samples", "temp"))
def jit_update_sdac_actor(
    rng: PRNGKey, actor: ContinuousDDPM, critic: Model,
    batch: Batch, num_reverse_samples: int, temp: float,
) -> tuple[PRNGKey, ContinuousDDPM, Metric]:
    # update actor using tnormal reverse sampling
    a0 = batch.action
    obs_repeat = batch.obs[jnp.newaxis, ...].repeat(num_reverse_samples, axis=0)

    rng, at, t, _, _, eps_reverse, a0_hat = reverse_samples(rng, actor, a0, num_reverse_samples)
    q0 = critic(obs_repeat, a0_hat).min(axis=0)
    weights = jax.nn.softmax(q0 / temp, axis=0)

    def actor_loss_fn(actor_params: Param, dropout_rng: PRNGKey) -> tuple[jnp.ndarray, Metric]:
        eps_pred = actor.apply(
            {"params": actor_params},
            at,
            t,
            condition=batch.obs,
            training=True,
            rngs={"dropout": dropout_rng},
        )
        loss = (weights * ((eps_pred[jnp.newaxis, ...] + eps_reverse) ** 2)).mean()
        return loss, {
            "loss/actor_loss": loss,
            "misc/weights": weights.mean(),
            "misc/weights_std": weights.std(0).mean(),
            "misc/weights_max": weights.max(0).mean(),
            "misc/weights_min": weights.min(0).mean(),
            "misc/eps_estimation_l1": jnp.abs((weights * eps_reverse).sum(axis=0)).mean(),
        }

    new_actor, actor_metrics = actor.apply_gradient(actor_loss_fn)
    return rng, new_actor, actor_metrics


class SDACAgent(OnlineAgent):
    """Soft diffusion actor-critic with minimum-Q reverse-sample weighting."""

    name = "SDACAgent"
    capabilities = Capabilities(Batch, "scalar_q_ensemble")

    def __init__(self, obs_dim: int, act_dim: int, cfg: SDACConfig, seed: int):
        if not isinstance(cfg, SDACConfig):
            raise TypeError("SDACAgent requires SDACConfig")
        super().__init__(obs_dim, act_dim, cfg, seed)
        self.rng, actor_rng, critic_rng = jax.random.split(self.rng, 3)
        self._init_models(actor_rng, critic_rng, ensemble_size=cfg.critic_ensemble_size)

    def train_step(self, batch: Batch, step: int) -> Metric:
        """Update both models from the pre-update critic. The caller step is unused."""
        self.validate_batch(batch)
        rng, critic, target, metrics = jit_update_qsm_critic(
            self.rng, self.actor, self.critic, self.critic_target, batch, self.cfg.discount, self.cfg.ema)
        self.rng, self.actor, actor_metrics = jit_update_sdac_actor(
            rng, self.actor, self.critic, batch, self.cfg.num_reverse_samples, self.cfg.temp)
        self.critic, self.critic_target = critic, target
        self._n_training_steps += 1
        return {**metrics, **actor_metrics}

    def sample_actions(self, obs: jax.Array, deterministic: bool = True) -> tuple[jax.Array, Metric]:
        """Advance RNG for [B,O] float32 input. Rank stochastic [B,A] draws or draw once."""
        self._check_sample(obs, deterministic)
        count = self.cfg.num_samples if deterministic else 1
        self.rng, actions = jit_sample_actions(self.rng, self.actor, self.critic, obs, count, count > 1)
        return (actions if count > 1 else actions[:, 0]), {}
