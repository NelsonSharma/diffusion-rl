# Adapted from FlowRL (c) 2022 typoverflow, MIT. See THIRD_PARTY_NOTICES.md and UPSTREAM.md.

"""The four numerical helpers used by DPPO, extracted from FlowRL's ppo.py."""

import jax
import jax.numpy as jnp


def compute_gae(
    terminated: jnp.ndarray,   # (T, B, 1)
    truncated: jnp.ndarray,    # (T, B, 1)
    rewards: jnp.ndarray,      # (T, B, 1)
    values: jnp.ndarray,       # (T, B, 1)
    next_values: jnp.ndarray,  # (T, B, 1)
    gae_lambda: float,
    gamma: float,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Bootstrap timeouts from their final observation and cut both episode boundaries.

    Only true termination suppresses the one-step bootstrap. It takes
    precedence if both flags are set. Values and flags have shape [T,B,1].
    """
    bootstrap = 1.0 - terminated
    trace = 1.0 - jnp.maximum(terminated, truncated)
    deltas = rewards + gamma * bootstrap * next_values - values
    gae_discount = trace * gamma * gae_lambda

    def gae_step(carry, x):
        delta_t, disc_t = x
        a_t = delta_t + disc_t * carry
        return a_t, a_t

    _, advantages = jax.lax.scan(
        gae_step,
        init=jnp.zeros_like(values[0]),
        xs=(deltas[::-1], gae_discount[::-1]),
    )
    advantages = advantages[::-1]
    lambda_returns = advantages + values
    return lambda_returns, advantages


def normalize_advantages(advantages: jnp.ndarray, eps: float = 1e-8) -> jnp.ndarray:
    return (advantages - advantages.mean()) / (advantages.std() + eps)


def clipped_value_loss(
    v_new: jnp.ndarray,
    v_old: jnp.ndarray,
    returns: jnp.ndarray,
    clip_epsilon: float,
    use_clipped: bool,
) -> jnp.ndarray:
    """rsl_rl-style clipped critic loss: max((v-R)^2, (v_clipped-R)^2)."""
    if use_clipped:
        v_clipped = v_old + jnp.clip(v_new - v_old, -clip_epsilon, clip_epsilon)
        loss_unclipped = (v_new - returns) ** 2
        loss_clipped_ = (v_clipped - returns) ** 2
        return jnp.maximum(loss_unclipped, loss_clipped_).mean()
    return ((v_new - returns) ** 2).mean()


def make_minibatch_indices(
    rng: jax.Array,
    total: int,
    num_minibatches: int,
    batch_size: int,
) -> jnp.ndarray:
    """Shuffle indices and slice into (num_minibatches, batch_size)."""
    perm = jax.random.permutation(rng, total)
    return perm[: num_minibatches * batch_size].reshape(num_minibatches, batch_size)
