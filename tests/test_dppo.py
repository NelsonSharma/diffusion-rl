"""DPPO chain scores, behavior snapshot, value fitting and update checks."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from diffusion_rl import DPPOAgent, RolloutBatch
from diffusion_rl._functional import clipped_value_loss, compute_gae, make_minibatch_indices
from diffusion_rl.dppo import jit_compute_chain_log_probs


def test_dppo_pinned_update(parity_dppo, parity_inputs):
    # Captured from FlowRL bae22f4 with no timeouts, see UPSTREAM.md.
    obs, rewards, ends = parity_inputs
    agent = DPPOAgent(4, 2, parity_dppo, seed=0)
    replay = DPPOAgent(4, 2, parity_dppo, seed=0)
    action, info = agent.sample_actions(obs)
    replay_action, replay_info = replay.sample_actions(obs)
    np.testing.assert_array_equal(action, replay_action)
    jax.tree.map(np.testing.assert_array_equal, info, replay_info)
    np.testing.assert_allclose(action, [
        [0.15610288, -0.52185434], [-0.56967, -1.0001336],
        [-1.0000123, -1.0000197], [-1.0001435, 1.0001599],
    ], atol=1e-5)

    behavior = agent.actor
    chains = info["action_chains"]
    scores = jit_compute_chain_log_probs(behavior, obs, chains, 4, 0.1)
    np.testing.assert_allclose(scores, [
        [-5., -5., -5., 0.04415703],
        [-5., -4.933938, -3.9616458, -1.5691578],
        [-5., -5., -2.1594787, -0.1757915],
        [-5., -2.9801805, -2.325738, -3.8142893],
    ], atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(info["log_prob"], scores.mean(-1, keepdims=True), atol=1e-6)

    rollout = RolloutBatch(
        obs=obs.reshape(2, 2, 4), next_obs=(obs + 1).reshape(2, 2, 4),
        actions=action.reshape(2, 2, 2), rewards=rewards.reshape(2, 2, 1),
        terminated=ends.reshape(2, 2, 1), truncated=jnp.zeros((2, 2, 1)),
        extras={key: x.reshape(2, 2, *x.shape[1:]) for key, x in info.items()},
    )
    with pytest.raises(ValueError, match="action_chains"):
        agent.train_step(replace(rollout, extras={"action_chains": chains}), step=0)
    metrics = agent.train_step(rollout, step=0)
    repeated = replay.train_step(rollout, step=0)
    jax.tree.map(np.testing.assert_array_equal, metrics, repeated)
    np.testing.assert_allclose([
        metrics["loss/policy_loss"], metrics["loss/value_loss"],
        metrics["misc/policy_ratio"], metrics["misc/returns_mean"],
    ], [-0.01539256, 0.89235830, 0.95381314, 0.72137332], atol=1e-5, rtol=1e-5)
    for model in (agent.actor, agent.critic):
        assert int(model.state.step) == 4  # two epochs, two minibatches
        assert all(np.isfinite(x).all() for x in jax.tree.leaves(model.state))
    np.testing.assert_array_equal(scores, jit_compute_chain_log_probs(behavior, obs, chains, 4, 0.1))
    updated = jit_compute_chain_log_probs(agent.actor, obs, chains, 4, 0.1)
    assert not np.allclose(updated, scores)


def test_value_clipping_and_minibatches():
    v, old, target = jnp.array([2., -2.]), jnp.zeros(2), jnp.array([2., 1.])
    assert clipped_value_loss(v, old, target, 0.25, False) == 4.5
    assert clipped_value_loss(v, old, target, 0.25, True) == (1.75**2 + 9) / 2
    indices = make_minibatch_indices(jax.random.PRNGKey(1), 6, 3, 2)
    assert indices.shape == (3, 2)
    np.testing.assert_array_equal(np.sort(indices.ravel()), np.arange(6))


def test_gae_masks():
    # Each column is a trajectory. The second row has a true terminal,
    # a timeout and an ordinary bootstrap, followed by a large reward.
    terminated = jnp.array([[0., 0., 0.], [1., 0., 0.], [0., 0., 0.]])[..., None]
    truncated = jnp.array([[0., 0., 0.], [0., 1., 0.], [0., 0., 0.]])[..., None]
    rewards = jnp.zeros_like(terminated).at[2].set(100.)
    values = jnp.full_like(rewards, 2.)
    next_values = jnp.full_like(rewards, 8.)
    returns, advantages = compute_gae(
        terminated, truncated, rewards, values, next_values, gae_lambda=0.5, gamma=0.5
    )
    # FlowRL uses V(s) on timeout and cuts both episode boundaries.
    expected = np.array([[1.5, 1.75, 8.875], [-2., -1., 27.5], [102., 102., 102.]])
    np.testing.assert_allclose(advantages[..., 0], expected)
    np.testing.assert_allclose(returns[..., 0], expected + 2)
