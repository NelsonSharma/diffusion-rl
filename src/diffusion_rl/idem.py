# Adapted from FlowRL (c) 2022 typoverflow, MIT. See THIRD_PARTY_NOTICES.md and UPSTREAM.md.

from functools import partial

import jax
import jax.numpy as jnp

from ._diffusion import ContinuousDDPM
from ._model import Model
from ._off_policy import reverse_samples
from .qsm import QSMAgent
from .config import IDEMConfig
from .types import Batch, Metric, Param, PRNGKey


@partial(jax.jit, static_argnames=("num_reverse_samples", "temp",))
def jit_update_idem_actor(
    rng: PRNGKey,
    actor: ContinuousDDPM,
    critic_target: Model,
    batch: Batch,
    num_reverse_samples: int,
    temp: float,
) -> tuple[PRNGKey, ContinuousDDPM, Metric]:
    a0 = batch.action
    obs_repeat = batch.obs[jnp.newaxis, ...].repeat(num_reverse_samples, axis=0)

    rng, at, t, alpha1, alpha2, _, a0_hat = reverse_samples(rng, actor, a0, num_reverse_samples)

    def minimum_q(action, obs):
        # Pairwise minimum keeps the tie derivative local to the two operands.
        # A fused reduce_min gradient can miss equal values after recomputation.
        q1, q2 = critic_target(obs, action)
        return jnp.minimum(q1, q2).mean()

    q_value_and_grad_fn = jax.vmap(jax.vmap(jax.value_and_grad(minimum_q)))
    q_value, q_grad = q_value_and_grad_fn(a0_hat, obs_repeat)
    scale = jnp.abs(q_grad).mean() + 1e-6
    q_grad = q_grad / temp / scale
    weight = jax.nn.softmax(q_value / temp / scale, axis=0)
    eps_estimation = - (alpha2 / alpha1) * jnp.sum(weight[:, :, jnp.newaxis] * q_grad, axis=0)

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
            "misc/weights": weight.mean(),
            "misc/weights_std": weight.std(0).mean(),
            "misc/weights_max": weight.max(0).mean(),
            "misc/weights_min": weight.min(0).mean(),
            "misc/scale": scale,
        }

    new_actor, actor_metrics = actor.apply_gradient(actor_loss_fn)
    return rng, new_actor, actor_metrics


class IDEMAgent(QSMAgent):
    """FlowRL's online iDEM adaptation with a QSM critic and weighted gradients."""

    name = "IDEMAgent"
    config_type = IDEMConfig

    def _actor_step(self, batch: Batch):
        return jit_update_idem_actor(self.rng, self.actor, self.critic_target, batch,
                                     self.cfg.num_reverse_samples, self.cfg.temp)
