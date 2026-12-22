"""Independent continuous schedule and DDPM calculations in float64."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from diffusion_rl import DPPOAgent
from diffusion_rl._diffusion import cosine_noise_schedule, linear_noise_schedule, quad_t_schedule
from diffusion_rl.dppo import jit_compute_chain_log_probs


def coefficients(name, t):
    t = np.asarray(t, dtype=np.float64)
    if name == "linear":
        alpha = np.exp(-0.5 * (0.1 * t + 9.95 * t**2))
    else:
        angle = np.pi / (2 * 1.008)
        alpha = np.cos(angle * (np.clip(t, 0, 0.9946) + 0.008)) / np.cos(angle * 0.008)
    return alpha, np.sqrt(1 - alpha**2)


@pytest.mark.parametrize("name,schedule", [
    ("linear", linear_noise_schedule), ("cosine", cosine_noise_schedule),
])
def test_continuous_schedules_and_grid(name, schedule):
    ts = quad_t_schedule(5, n=2., tmin=0.001, tmax=1.)
    np.testing.assert_allclose(ts, 0.001 + 0.999 * np.linspace(0, 1, 6)**2, atol=1e-7)
    alpha, sigma = schedule(ts)
    np.testing.assert_allclose((alpha, sigma), coefficients(name, ts), atol=1e-5)
    np.testing.assert_allclose(alpha**2 + sigma**2, 1, atol=1e-7)
    assert (np.diff(alpha) < 0).all() and (np.diff(sigma) > 0).all()


@pytest.mark.parametrize("name,clip", [("cosine", True), ("linear", False)])
def test_forward_noise_and_reverse_chain(dppo_config, name, clip):
    cfg = replace(dppo_config.diffusion, noise_schedule=name, steps=4, clip_sampler=clip)
    agent = DPPOAgent(3, 2, replace(dppo_config, diffusion=cfg), seed=4)
    actor = agent.actor
    key = jax.random.PRNGKey(17)
    x = jnp.arange(12, dtype=jnp.float32).reshape(2, 3, 2) / 12
    rng, noisy, time, eps = actor.add_noise(key, x)
    expected_key, time_key, noise_key = jax.random.split(key, 3)
    tmax = 0.9946 if name == "cosine" else 1.
    np.testing.assert_array_equal(rng, expected_key)
    assert time.shape == (2, 3, 1) and noisy.shape == eps.shape == x.shape
    np.testing.assert_allclose(time, jax.random.uniform(time_key, time.shape, minval=0.001, maxval=tmax))
    np.testing.assert_allclose(eps, jax.random.normal(noise_key, x.shape))
    alpha, sigma = coefficients(name, time)
    np.testing.assert_allclose(noisy, alpha * x + sigma * eps, atol=2e-6)

    obs = jnp.zeros((2, 3, 3), dtype=jnp.float32)
    rng, action, (states, predictions) = actor.sample(key, x, obs)
    assert states.shape == predictions.shape == (4, 2, 3, 2)
    np.testing.assert_array_equal(states[0], x)
    chain = np.concatenate([states, action[None]], axis=0)
    grid = np.linspace(0.001, tmax, 5)
    bars = coefficients(name, grid)[0]**2
    expected_scores = []
    clipped = False
    floor = 0.8  # exercise the scoring floor independently of the sampling std
    for k, i in enumerate(range(4, 0, -1)):
        key, _, draw = jax.random.split(key, 3)
        xt = chain[k].astype(np.float64)
        pred = actor(states[k], jnp.full((2, 3, 1), grid[i]), condition=obs)
        np.testing.assert_allclose(predictions[k], pred, atol=2e-6)
        estimate = (xt - np.sqrt(1 - bars[i]) * np.asarray(pred)) / np.sqrt(bars[i])
        beta = 1 - bars[i] / bars[i-1]
        c1 = np.sqrt(bars[i-1]) * beta / (1 - bars[i])
        c2 = np.sqrt(1 - beta) * (1 - bars[i-1]) / (1 - bars[i])
        bounded = np.clip(estimate, -1, 1) if clip else estimate
        clipped |= np.any(bounded != estimate)
        mean = c1 * bounded + c2 * xt
        noise = np.asarray(jax.random.normal(draw, x.shape)) if i > 1 else 0.
        np.testing.assert_allclose(chain[k+1], mean + np.sqrt(beta) * noise, atol=3e-5, rtol=2e-5)

        # FlowRL scores every step using an unclipped estimate, even for i=1.
        score_mean = c1 * estimate + c2 * xt
        std = max(np.sqrt(beta), floor)
        z = (chain[k+1] - score_mean) / std
        raw = -0.5 * np.sum(z**2 + np.log(2 * np.pi * std**2), axis=-1)
        expected_scores.append(np.clip(raw, -5., 2.))

    np.testing.assert_array_equal(rng, key)
    assert clipped == clip
    scores = jit_compute_chain_log_probs(
        actor, obs.reshape(6, 3), jnp.asarray(chain).reshape(5, 6, 2).transpose(1, 0, 2), 4, floor
    )
    # Dividing by the small cosine endpoint amplifies float32 roundoff.
    np.testing.assert_allclose(scores, np.array(expected_scores).reshape(4, 6).T,
                               atol=1e-5, rtol=2e-5)


def test_one_step_is_deterministic_given_initial_noise(dppo_config):
    cfg = replace(dppo_config, diffusion=replace(dppo_config.diffusion, steps=1))
    agent = DPPOAgent(3, 2, cfg, seed=10)
    x = jnp.ones((2, 2))
    obs = jnp.zeros((2, 3))
    first = agent.actor.sample(jax.random.PRNGKey(1), x, obs)[1]
    second = agent.actor.sample(jax.random.PRNGKey(2), x, obs)[1]
    np.testing.assert_array_equal(first, second)


@pytest.mark.parametrize("name,clip", [("cosine", True), ("linear", False)])
def test_matched_gaussian_sampling_and_density(dppo_config, name, clip):
    floor = 0.45
    cfg = replace(dppo_config.diffusion, steps=4, noise_schedule=name, clip_sampler=clip,
                  transition_mode="matched_gaussian", min_logprob_denoising_std=floor)
    agent = DPPOAgent(3, 2, replace(dppo_config, diffusion=cfg), seed=6)
    obs = jnp.ones((3, 3))
    key, start = jax.random.split(agent.rng)
    actions, info = agent.sample_actions(obs)
    chain = info["action_chains"]
    np.testing.assert_array_equal(chain[:, 0], jax.random.normal(start, actions.shape))
    np.testing.assert_array_equal(chain[:, -1], actions)

    grid = np.linspace(0.001, 0.9946 if name == "cosine" else 1., 5)
    bars = coefficients(name, grid)[0]**2
    for k, i in enumerate(range(4, 0, -1)):
        key, _, draw = jax.random.split(key, 3)
        xt = chain[:, k]
        eps = agent.actor(xt, jnp.full((3, 1), grid[i]), condition=obs)
        x0 = (np.asarray(xt) - np.sqrt(1 - bars[i]) * np.asarray(eps)) / np.sqrt(bars[i])
        if clip:
            x0 = np.clip(x0, -1., 1.)
        alpha = bars[i] / bars[i-1]
        mean = (np.sqrt(bars[i-1]) * (1 - alpha) * x0
                + np.sqrt(alpha) * (1 - bars[i-1]) * np.asarray(xt)) / (1 - bars[i])
        std = max(floor, np.sqrt(1 - alpha) if i > 1 else 0.)
        noise = np.asarray(jax.random.normal(draw, actions.shape))
        np.testing.assert_allclose(chain[:, k+1], mean + std * noise, atol=3e-5, rtol=2e-5)
        # With the same mean/std the standardized residual is the actual draw.
        expected = -0.5 * np.sum(noise**2 + np.log(2 * np.pi * std**2), axis=-1)
        np.testing.assert_allclose(info["behavior_scores"][:, k], expected, atol=2e-4)
    np.testing.assert_array_equal(agent.rng, key)
    # A far tail must not be censored by FlowRL's -5 score floor.
    tail = chain.at[:, -1].add(10.)
    scores = jit_compute_chain_log_probs(agent.actor, obs, tail, 4, floor)
    assert (scores[:, -1] < -5.).all()

    def final_score(endpoint):
        changed = chain.at[:, -1].set(endpoint)
        return jit_compute_chain_log_probs(agent.actor, obs, changed, 4, floor)[:, -1].sum()

    # The final coordinate gradient is analytic even in the far tail.
    gradient = jax.grad(final_score)(tail[:, -1])
    np.testing.assert_allclose(gradient, -(np.asarray(tail[:, -1]) - mean) / floor**2,
                               atol=2e-4, rtol=2e-5)
