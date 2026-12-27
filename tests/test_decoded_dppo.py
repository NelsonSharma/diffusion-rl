"""Decoder laws and equivalence to matched continuous DPPO on recorded chains."""

from dataclasses import replace
from math import erf, exp, pi, sqrt

from flax import serialization
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from diffusion_rl import (
    ActionBounds, ArgmaxDecoder, DACERAgent, DecodedDPPOAgent, DecodedDPPOConfig, DPMDAgent,
    DPPOAgent, IDEMAgent, OrdinalBins, QSMAgent, QVPOAgent, RolloutBatch, SDACAgent,
)


def test_regions_and_ties():
    z = jnp.array([[[1., 1., -1.], [-4., -1., -1.]], [[1., 2., 3.], [-2., -4., -3.]]])
    np.testing.assert_array_equal(ArgmaxDecoder(3).decode(z), [[[0], [1]], [[2], [0]]])
    bins = OrdinalBins((-.5, 0., 1.))
    assert bins.num_categories == 4
    x = jnp.array([[-99., -.5, -0., .9, 1., 70.]]).T
    np.testing.assert_array_equal(bins.decode(x)[:, 0], [0, 1, 2, 2, 3, 3])
    for decoder in (bins, ArgmaxDecoder(3)):
        with pytest.raises(ValueError, match="width"):
            decoder.decode(jnp.ones((2, 2)))
        with pytest.raises(ValueError, match="finite"):
            decoder.decode(jnp.full((2, decoder.latent_dim), jnp.nan))
        with pytest.raises(TypeError, match="float32"):
            decoder.decode(jnp.zeros((2, decoder.latent_dim), dtype=jnp.int32))


@pytest.mark.parametrize("decoder", [ArgmaxDecoder(2), OrdinalBins((.2,))])
def test_gaussian_region_probability_and_score(decoder):
    # Last transition conditional on its input. Reward equals the upper-category indicator.
    shift, sigma = .43, .8
    width = decoder.latent_dim
    noise = jax.random.normal(jax.random.PRNGKey(13), (65536, width))
    samples = (sigma * noise).at[:, -1].add(shift)
    reward = decoder.decode(samples)[:, 0].astype(jnp.float32)

    def objective(mu):
        # Hold the observations and the latent samples fixed in the score derivative.
        return jnp.mean(reward * jax.scipy.stats.norm.logpdf(samples[:, -1], mu, sigma))

    cut, scale = (0., sqrt(2) * sigma) if width == 2 else (.2, sigma)
    t = (shift - cut) / scale
    expected = .5 * (1 + erf(t / sqrt(2)))
    slope = exp(-.5 * t**2) / (sqrt(2 * pi) * scale)
    np.testing.assert_allclose(reward.mean(), expected, atol=.01)
    np.testing.assert_allclose(jax.grad(objective)(shift), slope, atol=.015)


@pytest.mark.parametrize("cuts", [(), (0., 0.), (.5, -.5), (1., 1. + 1e-9), (np.inf,), (True,), (1e50,)])
def test_invalid_thresholds(cuts):
    with pytest.raises(ValueError):
        OrdinalBins(cuts)


def matched(cfg):
    return replace(cfg, diffusion=replace(cfg.diffusion, transition_mode="matched_gaussian", t_max=.7))


def test_reject_unsupported_modes(dppo_config):
    for cls in (DPPOAgent, DPMDAgent, QVPOAgent, DACERAgent, QSMAgent, SDACAgent, IDEMAgent):
        with pytest.raises(ValueError, match="action_type"):
            cls.capabilities.check(action_type="discrete")
    DecodedDPPOAgent.capabilities.check(action_type="discrete", critic="scalar_v")
    with pytest.raises(ValueError, match="action_type"):
        DecodedDPPOAgent.capabilities.check(action_type="multidiscrete")
    for n in (True, 1, 2.5):
        with pytest.raises(ValueError, match="num_categories"):
            ArgmaxDecoder(n)
    decoder = ArgmaxDecoder(3)
    with pytest.raises(ValueError, match="matched_gaussian"):
        DecodedDPPOConfig(**vars(dppo_config), decoder=decoder)
    cfg = matched(dppo_config)
    with pytest.raises(TypeError, match="ArgmaxDecoder"):
        DecodedDPPOConfig(**vars(cfg), decoder="softmax")
    decoded = DecodedDPPOConfig(**vars(cfg), decoder=decoder)
    with pytest.raises(ValueError, match="action_bounds"):
        replace(decoded, action_bounds=ActionBounds((-1.,), (1.,)))
    with pytest.raises(ValueError, match="float32"):
        replace(decoded, diffusion=replace(cfg.diffusion, min_logprob_denoising_std=1e-50))
    with pytest.raises(ValueError, match="latent width"):
        DecodedDPPOAgent(4, 1, decoded, 0)
    with pytest.raises(TypeError, match="DecodedDPPOConfig"):
        DecodedDPPOAgent(4, 3, cfg, 0)
    with pytest.raises(TypeError, match="DecodedDPPOAgent"):
        DPPOAgent(4, 3, decoded, 0)


def collect(agent, obs):
    latent, extras = agent.sample_actions(obs)
    executed = extras["executed_actions"]
    assert executed.shape == (4, 1) and executed.dtype == jnp.int32
    assert latent.dtype == jnp.float32
    # Synthetic outcomes depend on the executed category only.
    rewards = jnp.array([1., -2., .25])[executed]
    def stack(x):
        return x.reshape(2, 2, *x.shape[1:])

    return RolloutBatch(
        obs=stack(obs), actions=stack(latent), next_obs=stack(obs + .5), rewards=stack(rewards),
        terminated=stack(jnp.array([[0.], [1.], [0.], [0.]])),
        truncated=stack(jnp.array([[1.], [0.], [0.], [0.]])),
        extras=jax.tree.map(stack, extras),
    )


def identical(a, b):
    jax.tree.map(np.testing.assert_array_equal, a, b)


@pytest.mark.parametrize("decoder", [ArgmaxDecoder(3), OrdinalBins((-.2, .3))])
def test_latent_update_and_resume(decoder, dppo_config, parity_inputs, tmp_path):
    obs, _, _ = parity_inputs
    cfg = matched(dppo_config)
    decoded = DecodedDPPOConfig(**vars(cfg), decoder=decoder)
    agent = DecodedDPPOAgent(4, decoder.latent_dim, decoded, 8)
    reference = DPPOAgent(4, decoder.latent_dim, cfg, 8)
    rollout = collect(agent, obs)
    latent, metadata = reference.sample_actions(obs)
    extras = dict(rollout.extras)
    executed = extras.pop("executed_actions")
    expected = np.argmax(latent, axis=-1) if decoder.latent_dim == 3 else np.digitize(
        latent[:, 0], np.asarray(decoder.thresholds, dtype=np.float32))
    np.testing.assert_array_equal(executed.ravel(), expected)
    np.testing.assert_array_equal(rollout.actions.reshape(latent.shape), latent)
    identical(extras, {k: v.reshape(2, 2, *v.shape[1:]) for k, v in metadata.items()})
    identical(agent.rng, reference.rng)

    original_scores = np.array(extras["behavior_scores"])
    before = agent.actor.params
    metrics = agent.train_step(rollout, step=0)
    plain = reference.train_step(replace(rollout, extras=extras), step=0)
    identical(metrics, plain)
    assert all(np.isfinite(x) for x in metrics.values())
    assert any(not np.array_equal(a, b) for a, b in zip(jax.tree.leaves(before),
                                                        jax.tree.leaves(agent.actor.params), strict=True))
    np.testing.assert_array_equal(rollout.extras["behavior_scores"], original_scores)
    for role in ("actor", "critic"):
        identical(serialization.to_state_dict(getattr(agent, role)),
                  serialization.to_state_dict(getattr(reference, role)))
    with pytest.raises(ValueError, match="Stale"):
        agent.train_step(rollout, step=1)

    path = tmp_path / "decoded.ckpt"
    agent.save_checkpoint(path)
    resumed = DecodedDPPOAgent.load_checkpoint(path)
    assert resumed.cfg == decoded
    identical(agent.sample_actions(obs), resumed.sample_actions(obs))
    with pytest.raises(ValueError, match="DPPOAgent"):
        DPPOAgent.load_checkpoint(path)


def test_invalid_execution_never_updates(dppo_config, parity_inputs):
    cfg = DecodedDPPOConfig(**vars(matched(dppo_config)), decoder=OrdinalBins((-.2, .3)))
    agent = DecodedDPPOAgent(4, 1, cfg, seed=8)
    rollout = collect(agent, parity_inputs[0])
    extras = dict(rollout.extras)
    a = extras.pop("executed_actions")
    key = agent.rng
    with pytest.raises(ValueError, match="executed_actions"):
        agent.train_step(replace(rollout, extras=extras), step=0)
    for invalid in (a.astype(jnp.float32), a[..., 0], (a + 1) % 3, a + 3):
        with pytest.raises((ValueError, TypeError), match="executed_actions"):
            agent.train_step(replace(rollout, extras=dict(extras, executed_actions=invalid)), step=0)
    with pytest.raises(TypeError, match="float32"):
        agent.train_step(replace(rollout, actions=a), step=0)
    for field, bad in (
        ("action_chains", extras["action_chains"].at[0, 0, 0, 0].set(jnp.inf)),
        ("matched_gaussian", ~extras["matched_gaussian"]),
        ("behavior_scores", extras["behavior_scores"] * jnp.nan),
    ):
        with pytest.raises(ValueError):
            agent.train_step(replace(rollout, extras={**rollout.extras, field: bad}), step=0)
    assert agent.actor.state.step == agent.critic.state.step == 0
    identical(key, agent.rng)
