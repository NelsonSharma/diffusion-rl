# Adapted from FlowRL (c) 2022 typoverflow, MIT. See THIRD_PARTY_NOTICES.md and UPSTREAM.md.

"""Shared host-side initialization and input checks."""

import jax
import jax.numpy as jnp

from .config import DPMDConfig, DPPOConfig


def check_array(name: str, array: jax.Array, shape: tuple[int, ...]) -> None:
    if array.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {array.shape}")
    if array.dtype != jnp.float32:
        raise TypeError(f"{name} must have dtype float32, got {array.dtype}")


class BaseAgent:
    def __init__(self, obs_dim: int, act_dim: int, cfg: DPMDConfig | DPPOConfig, seed: int) -> None:
        if obs_dim <= 0 or act_dim <= 0:
            raise ValueError("obs_dim and act_dim must be positive")
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.cfg = cfg
        self.rng = jax.random.PRNGKey(seed)

    def _check_obs(self, obs: jax.Array) -> None:
        if obs.ndim != 2 or not obs.shape[0]:
            raise ValueError("Expected non-empty observations [B,O]")
        check_array("obs", obs, (obs.shape[0], self.obs_dim))
