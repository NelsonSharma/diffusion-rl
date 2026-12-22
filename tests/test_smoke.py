"""Synthetic CPU exercises of the installed agents, with no collection loop."""

from dataclasses import replace

import jax.numpy as jnp
import numpy as np
import pytest

from diffusion_rl import Batch, DPMDAgent, DPPOAgent, RolloutBatch


def test_dpmd_single_candidate_preserves_vector(dpmd_config):
    cfg = replace(dpmd_config, num_samples=1)
    obs = jnp.ones((3, 4))
    selected, _ = DPMDAgent(4, 2, cfg, seed=7).sample_actions(obs)
    single, _ = DPMDAgent(4, 2, cfg, seed=7).sample_actions(obs, deterministic=False)
    assert selected.shape == (3, 2)
    np.testing.assert_allclose(selected, single, atol=1e-6)


def test_dpmd_cpu(dpmd_config):
    agent = DPMDAgent(4, 2, dpmd_config, seed=0)
    obs = jnp.ones((3, 4))
    action, info = agent.sample_actions(obs)
    assert action.shape == (3, 2) and action.dtype == jnp.float32
    assert np.isfinite(action).all() and info == {}
    batch = Batch(obs, action, jnp.ones((3, 1)), jnp.zeros((3, 1)), obs + 1)
    with pytest.raises(ValueError, match="reward"):
        agent.train_step(replace(batch, reward=batch.reward[:, 0]), step=0)
    with pytest.raises(ValueError, match="binary"):
        agent.train_step(replace(batch, terminal=batch.terminal + 0.5), step=0)
    metrics = agent.train_step(batch, step=0)
    assert {"loss/critic_loss", "loss/actor_loss", "loss/temp_loss"} <= metrics.keys()
    assert np.isfinite(list(metrics.values())).all()


def test_dppo_cpu(dppo_config):
    agent = DPPOAgent(4, 2, dppo_config, seed=0)
    obs = jnp.arange(16, dtype=jnp.float32).reshape(2, 2, 4) / 16
    action, info = agent.sample_actions(obs.reshape(4, 4))
    assert action.shape == (4, 2) and action.dtype == jnp.float32
    assert info["log_prob"].shape == (4, 1)
    assert info["action_chains"].shape == (4, 3, 2)
    np.testing.assert_array_equal(info["action_chains"][:, -1], action)
    rollout = RolloutBatch(
        obs=obs, actions=action.reshape(2, 2, 2), next_obs=obs + 1,
        rewards=jnp.ones((2, 2, 1)), truncated=jnp.zeros((2, 2, 1)),
        terminated=jnp.zeros((2, 2, 1)),
        extras={name: x.reshape(2, 2, *x.shape[1:]) for name, x in info.items()},
    )
    metrics = agent.train_step(rollout, step=0)
    assert {"loss/policy_loss", "loss/value_loss"} <= metrics.keys()
    assert np.isfinite(list(metrics.values())).all()


def test_config_rejects_invalid_diffusion(dpmd_config, dppo_config):
    with pytest.raises(ValueError, match="steps"):
        replace(dpmd_config.diffusion, steps=0)
    with pytest.raises(ValueError, match="noise_schedule"):
        replace(dppo_config.diffusion, noise_schedule="unknown")
