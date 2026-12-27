"""Restart each learner from a file and compare the next CPU update and draw."""

from dataclasses import replace

from flax import serialization
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from diffusion_rl import (
    ActionBounds, AdamConfig, DACERAgent, DACERConfig, DPMDAgent, DPPOAgent, IDEMAgent, IDEMConfig,
    QSMAgent, QSMConfig, QVPOAgent, QVPOConfig, RolloutBatch, SDACAgent, SDACConfig,
)
from diffusion_rl.networks import Network
from online_inputs import config


def equal(left, right):
    assert jax.tree.structure(left) == jax.tree.structure(right)
    for x, y in zip(jax.tree.leaves(left), jax.tree.leaves(right), strict=True):
        np.testing.assert_array_equal(x, y)
        assert np.isfinite(y).all()


def equal_agents(left, right):
    assert left.cfg == right.cfg
    assert vars(left).keys() == vars(right).keys()
    # Check every instance attribute, independently of the checkpoint field list.
    for key, value in vars(left).items():
        if key != "cfg":
            equal(serialization.to_state_dict(value), serialization.to_state_dict(vars(right)[key]))


def rollout(agent, batch):
    actions, extras = agent.sample_actions(batch.obs)
    return RolloutBatch(batch.obs[None], actions[None], batch.next_obs[None], batch.reward[None],
                        jnp.zeros_like(batch.terminal[None]), batch.terminal[None],
                        {k: v[None] for k, v in extras.items()})


@pytest.mark.parametrize("agent_type,options", [
    (DPMDAgent, None), (DPPOAgent, "flowrl"), (DPPOAgent, "matched_gaussian"),
    (DACERAgent, DACERConfig), (QVPOAgent, QVPOConfig), (QSMAgent, QSMConfig),
    (SDACAgent, SDACConfig), (IDEMAgent, IDEMConfig),
])
def test_restart(tmp_path, batch, dpmd_config, dppo_config, agent_type, options):
    schedule = AdamConfig(b1=.8, b2=.95, end_lr=.0001, lr_decay_steps=5)
    if agent_type is DPMDAgent:
        diff = replace(dpmd_config.diffusion, conditioner=Network("mlp", (8,), "elu", dropout=.2))
        cfg = replace(dpmd_config, diffusion=diff, temp_optimizer=schedule)
    elif agent_type is DPPOAgent:
        cfg = replace(dppo_config, diffusion=replace(dppo_config.diffusion, transition_mode=options))
    elif agent_type is DACERAgent:
        cfg = config(options, alpha_optimizer=schedule, target_entropy=-.5)
    else:
        cfg = config(options)
    cfg = replace(cfg, actor_optimizer=schedule, critic_optimizer=AdamConfig(eps_root=.001),
                  action_bounds=ActionBounds((-2., 0.), (3., 1.)))
    original = agent_type(4, 2, cfg, seed=9)
    on_policy = agent_type is DPPOAgent
    for i in range(3 if agent_type is DACERAgent else 2):
        original.train_step(rollout(original, batch) if on_policy else batch, step=i)
    data = rollout(original, batch) if on_policy else batch
    path = tmp_path / "learner.ckpt"
    original.save_checkpoint(path)
    resumed = agent_type.load_checkpoint(path)
    equal_agents(original, resumed)
    equal(original.train_step(data, step=11), resumed.train_step(data, step=11))
    equal(original.sample_actions(batch.obs), resumed.sample_actions(batch.obs))
    if agent_type in (QSMAgent, IDEMAgent, QVPOAgent):
        equal(original.sample_actions(batch.obs, deterministic=False),
              resumed.sample_actions(batch.obs, deterministic=False))
    equal_agents(original, resumed)


def test_custom_factory(tmp_path, dpmd_config):
    def factory():
        return Network("mlp", (5,), "relu").build()

    cfg = replace(dpmd_config, diffusion=replace(dpmd_config.diffusion, conditioner=factory))
    agent = DPMDAgent(4, 2, cfg, seed=7)
    objects = {"encoder-v1": factory}
    path = tmp_path / "custom.ckpt"
    agent.save_checkpoint(path, custom_objects=objects)
    with pytest.raises(ValueError, match="custom_objects"):
        agent.save_checkpoint(path)
    with pytest.raises(ValueError, match="encoder-v1"):
        DPMDAgent.load_checkpoint(path)
    equal_agents(agent, DPMDAgent.load_checkpoint(path, custom_objects=objects))


def test_incompatible_file(tmp_path, dpmd_config):
    path = tmp_path / "agent.ckpt"
    DPMDAgent(4, 2, dpmd_config, seed=1).save_checkpoint(path)
    with pytest.raises(ValueError, match="DPPOAgent"):
        DPPOAgent.load_checkpoint(path)
    raw = serialization.msgpack_restore(path.read_bytes())
    path.write_bytes(serialization.msgpack_serialize(dict(raw, schema=42)))
    with pytest.raises(ValueError, match="schema"):
        DPMDAgent.load_checkpoint(path)
    incomplete = dict(raw["state"])
    del incomplete["temp"]
    path.write_bytes(serialization.msgpack_serialize(dict(raw, state=incomplete)))
    with pytest.raises(ValueError):
        DPMDAgent.load_checkpoint(path)
    for bad_key in (np.zeros(1, dtype=np.uint32), np.zeros(2, dtype=np.float32)):
        raw["state"]["rng"] = bad_key
        path.write_bytes(serialization.msgpack_serialize(raw))
        with pytest.raises(ValueError, match="shape or dtype"):
            DPMDAgent.load_checkpoint(path)
