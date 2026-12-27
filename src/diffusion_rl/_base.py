# Adapted from FlowRL (c) 2022 typoverflow, MIT. See THIRD_PARTY_NOTICES.md and UPSTREAM.md.

"""Shared host-side initialization and input checks."""

from collections.abc import Mapping
from numbers import Integral
from pathlib import Path
from typing import Self

import jax
import jax.numpy as jnp

from . import _checkpoint
from ._validation import _count
from .config import DPMDConfig, DPPOConfig, _OffPolicyConfig
from .types import Batch, Capabilities


def check_array(name: str, array: jax.Array, shape: tuple[int, ...], dtype=jnp.float32) -> None:
    if array.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {array.shape}")
    if array.dtype != dtype:
        raise TypeError(f"{name} must have dtype {jnp.dtype(dtype)}, got {array.dtype}")


class BaseAgent:
    _state_fields = ("rng", "actor", "critic")

    def __init__(self, obs_dim: int, act_dim: int, cfg: DPMDConfig | DPPOConfig | _OffPolicyConfig, seed: int) -> None:
        _count("obs_dim", obs_dim)
        _count("act_dim", act_dim)
        if isinstance(seed, bool) or not isinstance(seed, Integral):
            raise ValueError("seed must be an integer")
        if cfg.action_bounds is not None and len(cfg.action_bounds.low) != act_dim:
            raise ValueError("Action bounds must match act_dim")
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.cfg = cfg
        self.rng = jax.random.PRNGKey(seed)

    def save_checkpoint(self, path: str | Path, *, custom_objects: Mapping[str, object] | None = None) -> None:
        """Atomically replace a local file with the complete learner between host calls.

        Provide stable names for injected modules and factories. External data
        and collection state belong to the caller. The parent must exist.
        """
        _checkpoint.save(self, Path(path), custom_objects or {})

    @classmethod
    def load_checkpoint(cls, path: str | Path, *, custom_objects: Mapping[str, object] | None = None) -> Self:
        """Rebuild a learner from a trusted file and the same custom definitions."""
        return _checkpoint.load(cls, Path(path), custom_objects or {})

    def _check_obs(self, obs: jax.Array) -> None:
        if obs.ndim != 2 or not obs.shape[0]:
            raise ValueError("Expected non-empty observations [B,O]")
        check_array("obs", obs, (obs.shape[0], self.obs_dim))


class OffPolicyAgent(BaseAgent):
    _state_fields = BaseAgent._state_fields + ("critic_target", "_n_training_steps")
    capabilities = Capabilities(Batch, "twin_scalar_q")

    def _check_sample(self, obs: jax.Array, deterministic: bool) -> None:
        if not isinstance(deterministic, bool):
            raise TypeError("deterministic must be a static bool")
        self._check_obs(obs)

    def validate_batch(self, batch: Batch) -> None:
        """Check the off-policy transition batch on the host without changing learner state."""
        if not isinstance(batch, self.capabilities.batch_type):
            raise TypeError("Expected Batch")
        self._check_obs(batch.obs)
        B = batch.obs.shape[0]
        check_array("next_obs", batch.next_obs, batch.obs.shape)
        check_array("action", batch.action, (B, self.act_dim))
        check_array("reward", batch.reward, (B, 1))
        check_array("terminal", batch.terminal, (B, 1))
        if not jnp.all((batch.terminal == 0) | (batch.terminal == 1)):
            raise ValueError("terminal must be binary")
