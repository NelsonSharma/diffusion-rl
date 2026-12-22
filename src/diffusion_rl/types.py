# Adapted from FlowRL (c) 2022 typoverflow, MIT. See THIRD_PARTY_NOTICES.md and UPSTREAM.md.

"""Numerical input batches for continuous actions."""

from dataclasses import dataclass, field
from functools import partial
from typing import Any

import jax
import jax.numpy as jnp

PRNGKey = jax.Array
Param = dict[str, Any]
Metric = dict[str, jax.Array]


@partial(
    jax.tree_util.register_dataclass,
    data_fields=["obs", "action", "reward", "terminal", "next_obs"],
    meta_fields=[],
)
@dataclass
class Batch:
    """DPMD float32 transitions with leading axis B.

    Observations [B,O], actions [B,A], reward and terminal [B,1].
    Set terminal to 1 only for true termination. Supply the final next_obs
    for time limits so the critic can bootstrap.
    """

    obs: jnp.ndarray
    action: jnp.ndarray
    reward: jnp.ndarray
    terminal: jnp.ndarray
    next_obs: jnp.ndarray


@partial(
    jax.tree_util.register_dataclass,
    data_fields=["obs", "actions", "rewards", "truncated", "terminated", "next_obs", "extras"],
    meta_fields=[],
)
@dataclass
class RolloutBatch:
    """DPPO float32 rollout, ordered by time T then batch B.

    extras["action_chains"] holds [T,B,K+1,A] from one unchanged actor.
    Preserve the sampled action and separate binary termination and timeout flags.
    """

    obs: jnp.ndarray          # (T, B, obs_dim)
    actions: jnp.ndarray      # (T, B, act_dim)
    next_obs: jnp.ndarray     # (T, B, obs_dim)
    rewards: jnp.ndarray      # (T, B, 1)
    truncated: jnp.ndarray    # (T, B, 1) — 1 if time-limited
    terminated: jnp.ndarray   # (T, B, 1) — 1 if truly done, 0 otherwise
    extras: dict[str, jnp.ndarray] = field(default_factory=dict)
