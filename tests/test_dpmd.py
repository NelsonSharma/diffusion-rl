"""Pinned CPU outputs and independent checks of the DPMD update."""

import jax
import jax.numpy as jnp
import numpy as np

from diffusion_rl import Batch, DPMDAgent
from diffusion_rl.dpmd import _particle_weights, jit_sample_actions


def test_particle_weights():
    q = jnp.array([[1., 3., 2.], [-20., -20., -20.]])
    temp = 0.75
    weights = _particle_weights(q, temp)
    expected = np.exp((np.asarray(q) - np.max(q, axis=1, keepdims=True)) / temp)
    expected /= expected.sum(axis=1, keepdims=True)
    np.testing.assert_allclose(weights, expected, atol=2e-6)


def test_particle_weights_at_large_offsets():
    q = jnp.array([[1e8, 1e8], [1000., 1000.0001], [1e36, 1e36]], dtype=jnp.float32)
    weights = jax.jit(_particle_weights)(q, 1e-4)
    centered = np.asarray(q, dtype=np.float64)
    expected = np.exp((centered - centered.max(axis=1, keepdims=True)) / 1e-4)
    np.testing.assert_allclose(weights, expected / expected.sum(axis=1, keepdims=True), atol=1e-6)
    np.testing.assert_allclose(weights.sum(axis=1), 1., atol=1e-6)


def test_dpmd_reference_updates(dpmd_config, parity_inputs):
    obs, rewards, ends = parity_inputs
    agent = DPMDAgent(4, 2, dpmd_config, seed=0)
    replay = DPMDAgent(4, 2, dpmd_config, seed=0)
    rng = agent.rng
    actions, _ = agent.sample_actions(obs)
    np.testing.assert_array_equal(actions, replay.sample_actions(obs)[0])
    assert not np.array_equal(rng, agent.rng)

    # The critic ranks whole candidate vectors by their lower twin Q.
    _, candidates = jit_sample_actions(rng, agent.actor, agent.critic, obs, 2, False)
    conditions = jnp.broadcast_to(obs[:, None, :], (4, 2, 4))
    q = agent.critic(conditions, candidates)
    assert q.shape == (2, 4, 2, 1)
    selected = q.min(0)[..., 0].argmax(-1)
    np.testing.assert_allclose(actions, candidates[jnp.arange(4), selected], atol=1e-6)

    # FlowRL bae22f4, see UPSTREAM.md for the reference procedure.
    np.testing.assert_allclose(actions, [
        [-1.0000502, 0.9999895], [-1.0000056, 1.0000416],
        [0.50296694, 1.000063], [1.0000395, 1.0000132],
    ], atol=1e-5)
    expected_losses = [
        [0.77954644, 0.31725872, 0.47952843],
        [1.31513691, 0.47087133, 0.46500865],
        [0.60443676, 0.68293089, 0.47939739],
    ]
    batch = Batch(obs, actions, rewards, ends, obs + 1)
    # Reconstruct the one-step target with pre-update twin Q and the critic key.
    critic_key = jax.random.split(agent.rng, 5)[1]
    _, next_actions = jit_sample_actions(
        critic_key, agent.actor, agent.critic_target, batch.next_obs, 1, False
    )
    target_q = agent.critic_target(batch.next_obs, next_actions[:, 0]).min(axis=0)
    backup = rewards + dpmd_config.discount * (1 - ends) * target_q
    expected_critic_loss = jnp.mean((agent.critic(obs, actions) - backup)**2)
    for i, expected in enumerate(expected_losses):
        old_target = agent.critic_target.params
        old_reference = agent.actor_target.params
        old_actor = agent.actor.params
        temp = agent.temp()
        metrics = agent.train_step(batch, step=99)
        repeat = replay.train_step(batch, step=99)
        for key in metrics:
            np.testing.assert_array_equal(metrics[key], repeat[key])
        losses = [metrics["loss/" + name + "_loss"] for name in ("actor", "critic", "temp")]
        if i == 0:
            np.testing.assert_allclose(losses[1], expected_critic_loss, atol=1e-6)
        np.testing.assert_allclose(losses, expected, atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(metrics["misc/weights"], 1, atol=1e-6)
        np.testing.assert_allclose(losses[2], temp * (
            dpmd_config.target_kl + metrics["misc/entropy"] - np.log(dpmd_config.num_particles)
        ), atol=1e-6)
        assert 0 < agent.temp() < temp
        assert agent._n_training_steps == i + 1
        assert any(not np.array_equal(a, b) for a, b in zip(
            jax.tree.leaves(old_actor), jax.tree.leaves(agent.actor.params), strict=True
        ))
        reference = agent.actor.params if i in (0, 2) else old_reference
        jax.tree.map(np.testing.assert_array_equal, agent.actor_target.params, reference)
        rate = dpmd_config.ema
        expected_target = jax.tree.map(
            lambda new, old: rate * new + (1 - rate) * old, agent.critic.params, old_target
        )
        jax.tree.map(lambda a, b: np.testing.assert_allclose(a, b, atol=1e-6),
                     agent.critic_target.params, expected_target)
        for model in (agent.actor, agent.critic, agent.temp):
            assert int(model.state.step) == i + 1
            assert all(np.isfinite(x).all() for x in jax.tree.leaves(model.state))
