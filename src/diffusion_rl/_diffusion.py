# Adapted from FlowRL (c) 2022 typoverflow, MIT. See THIRD_PARTY_NOTICES.md and UPSTREAM.md.

"""Continuous-time noising and the DDPM sampling path used by both agents."""

from functools import partial
from typing import Callable, Optional, Sequence, Tuple

import flax.linen as nn
import jax
import jax.numpy as jnp
import optax
from flax.struct import dataclass, field
from flax.training.train_state import TrainState

from ._model import Model
from .config import OffPolicyDiffusionConfig, DPPODiffusionConfig
from .types import PRNGKey


@partial(jax.jit, static_argnames=("beta0", "beta1"))
def linear_noise_schedule(t, beta0: float=0.1, beta1: float=20.0):
    log_alpha = -(beta1 - beta0) / 4.0 * (t**2) - beta0 / 2.0 * t
    alpha = jnp.exp(log_alpha)
    sigma = jnp.sqrt(1.0 - alpha**2)
    return alpha, sigma


@partial(jax.jit, static_argnames=("s"))
def cosine_noise_schedule(t, s: float = 0.008):
    alpha = jnp.cos(jnp.pi / 2.0 * (t.clip(0., 0.9946) + s) / (1 + s)) / jnp.cos(
        jnp.pi / 2.0 * s / (1 + s))
    sigma = jnp.sqrt(1.0 - alpha**2)
    return alpha, sigma


@partial(jax.jit, static_argnames=("T", "n", "tmin", "tmax"))
def quad_t_schedule(T: int, n: float=1.0, tmin: float=1e-3, tmax: float=1.0):
    schedule = (tmax - tmin) * (
        jnp.linspace(0, 1, T+1, dtype=jnp.float32) ** n
    ) + tmin
    return schedule


@dataclass
class ContinuousDDPM(Model):
    state: TrainState
    dropout_rng: PRNGKey = field(pytree_node=True)
    x_dim: int = field(pytree_node=False, default=None)
    steps: int = field(pytree_node=False, default=None)
    clip_sampler: bool = field(pytree_node=False, default=None)
    x_min: float = field(pytree_node=False, default=None)
    x_max: float = field(pytree_node=False, default=None)
    t_schedule_n: float = field(pytree_node=False, default=None)
    t_diffusion: Tuple[float, float] = field(pytree_node=False, default=None)
    sampling_std_floor: float | None = field(pytree_node=False, default=None)
    noise_schedule_func: Callable = field(pytree_node=False, default=None)

    @classmethod
    def create(
        cls,
        network: nn.Module,
        rng: PRNGKey,
        inputs: Sequence[jnp.ndarray],
        x_dim: int,
        config: OffPolicyDiffusionConfig | DPPODiffusionConfig,
        optimizer: Optional[optax.GradientTransformation]=None,
        clip_grad_norm: float=None,
        sampling_std_floor: float | None = None,
    ) -> 'ContinuousDDPM':
        ret = super().create(network, rng, inputs, optimizer, clip_grad_norm)

        if config.noise_schedule == "cosine":
            schedule = cosine_noise_schedule
            if config.cosine_s is not None:
                schedule = partial(schedule, s=config.cosine_s)
        else:
            schedule = linear_noise_schedule
            if config.beta0 is not None or config.beta1 is not None:
                schedule = partial(schedule,
                                   beta0=0.1 if config.beta0 is None else config.beta0,
                                   beta1=20.0 if config.beta1 is None else config.beta1)

        actor = ret.replace(
            x_dim=x_dim,
            sampling_std_floor=sampling_std_floor,
            steps=config.steps,
            clip_sampler=config.clip_sampler,
            x_min=config.x_min,
            x_max=config.x_max,
            t_schedule_n=config.t_schedule_n,
            t_diffusion=config.time_bounds,
            noise_schedule_func=schedule,
        )
        # A strictly increasing real grid can still collapse in float32.
        _, bars, _, betas = actor.coefficients()
        if not (jnp.all((bars > 0) & (bars < 1)) and jnp.all(betas[1:] > 0)):
            raise ValueError("Schedule needs strictly decreasing float32 squared signals in (0,1)")
        return actor

    @jax.jit
    def add_noise(self, rng, x0):
        rng, t_rng, noise_rng = jax.random.split(rng, 3)
        t = jax.random.uniform(t_rng, (*x0.shape[:-1], 1), dtype=jnp.float32, minval=self.t_diffusion[0], maxval=self.t_diffusion[1])
        eps = jax.random.normal(noise_rng, x0.shape, dtype=jnp.float32)

        alpha, sigma = self.noise_schedule_func(t)
        xt = alpha * x0 + sigma * eps
        return rng, xt, t, eps

    def coefficients(self):
        """Increasing time grid and DDPM coefficients indexed from 1 through K."""
        ts = quad_t_schedule(self.steps, n=self.t_schedule_n,
                             tmin=self.t_diffusion[0], tmax=self.t_diffusion[1])
        bars = self.noise_schedule_func(ts)[0] ** 2
        alphas = jnp.concat([jnp.ones((1,)), bars[1:] / bars[:-1]])
        return ts, bars, alphas, 1 - alphas

    def reverse_stats(self, xt, eps, i, bars, alphas, betas, *, flowrl_score_floor=None):
        """Return mean and scalar std. Only the legacy score departs from sampling."""
        x0 = (xt - jnp.sqrt(1 - bars[i]) * eps) / jnp.sqrt(bars[i])
        if self.clip_sampler and flowrl_score_floor is None:
            x0 = jnp.clip(x0, self.x_min, self.x_max)
        c1 = jnp.sqrt(bars[i-1]) * betas[i] / (1 - bars[i])
        c2 = jnp.sqrt(alphas[i]) * (1 - bars[i-1]) / (1 - bars[i])
        mean = c1 * x0 + c2 * xt

        if flowrl_score_floor is not None:
            return mean, jnp.maximum(jnp.sqrt(betas[i]), flowrl_score_floor)
        std = (i > 1) * jnp.sqrt(betas[i])
        if self.sampling_std_floor is not None:
            std = jnp.maximum(std, self.sampling_std_floor)
        return mean, std

    @partial(jax.jit, static_argnames=("training",))
    def sample(
        self,
        rng: PRNGKey,
        xT: jnp.ndarray,
        condition: jnp.ndarray,
        *,
        training: bool = False,
    ) -> Tuple[PRNGKey, jnp.ndarray, Tuple[jnp.ndarray, jnp.ndarray]]:
        steps = self.steps
        ts, bars, alphas, betas = self.coefficients()
        t_proto = jnp.ones((*xT.shape[:-1], 1), dtype=jnp.int32)

        def fn(input_tuple, i):
            rng_, xt = input_tuple
            rng_, dropout_key, key_ = jax.random.split(rng_, 3)
            input_t = t_proto * ts[i]
            eps_theta = self(xt, input_t, condition=condition, training=training,
                             rngs={"dropout": dropout_key} if training else None)

            mean, std = self.reverse_stats(xt, eps_theta, i, bars, alphas, betas)
            xt_1 = mean + std * jax.random.normal(key_, mean.shape)
            return (rng_, xt_1), (xt, eps_theta)

        (rng, action), history = jax.lax.scan(fn, (rng, xT), jnp.arange(steps, 0, -1), unroll=True)
        return rng, action, history
