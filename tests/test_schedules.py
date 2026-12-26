"""Shared schedule settings across online, reference and scoring paths."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from diffusion_rl import DPMDAgent, DPPOAgent


def test_dpmd_linear_forward_and_reference_grid(dpmd_config):
    cfg = replace(dpmd_config.diffusion, noise_schedule="linear", steps=3, t_schedule_n=2.,
                  t_min=.1, t_max=.8, beta0=.4, beta1=4.)
    agent = DPMDAgent(3, 2, replace(dpmd_config, diffusion=cfg), seed=4)
    grid = .1 + .7 * np.linspace(0., 1., 4)**2
    for actor in (agent.actor, agent.actor_target):
        ts, bars, _, _ = actor.coefficients()
        np.testing.assert_allclose(ts, grid, atol=1e-7)
        np.testing.assert_allclose(bars, np.exp(-.4 * grid - 1.8 * grid**2), atol=1e-7)
        _, noisy, time, eps = actor.add_noise(jax.random.PRNGKey(1), jnp.ones((8, 2)))
        assert jnp.all((time >= .1) & (time < .8))
        a = np.exp(-.2 * time - .9 * time**2)
        np.testing.assert_allclose(noisy, a + np.sqrt(1 - a**2) * eps, atol=2e-6)


def test_dppo_custom_cosine_scores(dppo_config):
    cfg = replace(dppo_config.diffusion, cosine_s=.05, t_min=.01, t_max=.9, t_schedule_n=2.,
                  transition_mode="matched_gaussian")
    agent = DPPOAgent(3, 2, replace(dppo_config, diffusion=cfg), seed=7)
    obs = jnp.ones((2, 3))
    _, info = agent.sample_actions(obs)
    ts = .01 + .89 * np.linspace(0, 1, 3)**2
    angle = np.pi / 2 / 1.05
    bars = (np.cos(angle * (ts + .05)) / np.cos(angle * .05))**2
    for k, i in enumerate((2, 1)):
        xt, prev = info["action_chains"][:, k], info["action_chains"][:, k+1]
        eps = agent.actor(xt, jnp.full((2, 1), ts[i]), obs)
        xt, prev, eps = (np.asarray(v, dtype=np.float64) for v in (xt, prev, eps))
        clean = np.clip((xt - np.sqrt(1 - bars[i]) * eps) / np.sqrt(bars[i]), -1, 1)
        alpha = bars[i] / bars[i-1]
        mean = (np.sqrt(bars[i-1]) * (1 - alpha) * clean
                + np.sqrt(alpha) * (1 - bars[i-1]) * xt) / (1 - bars[i])
        std = max(np.sqrt(1 - alpha) if i > 1 else 0., cfg.min_logprob_denoising_std)
        score = -.5 * np.sum(((prev - mean) / std)**2 + np.log(2 * np.pi * std**2), axis=-1)
        np.testing.assert_allclose(info["behavior_scores"][:, k], score, atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("opts", [
    {"t_min": 0}, {"t_max": 1.}, {"t_schedule_n": 0.}, {"cosine_s": -.5},
    {"beta0": .1}, {"noise_schedule": "linear", "cosine_s": .1},
    {"noise_schedule": "linear", "beta1": 0.}, {"t_schedule_n": 100.},
])
def test_invalid_or_degenerate_grid(dppo_config, opts):
    with pytest.raises(ValueError):
        DPPOAgent(3, 2, replace(dppo_config, diffusion=replace(dppo_config.diffusion, **opts)), seed=7)


def test_inactive_clip_settings_stay_unsupported(dppo_config):
    for option in ("clip_epsilon_base", "clip_epsilon_rate"):
        with pytest.raises(TypeError, match=option):
            replace(dppo_config, **{option: .05})
