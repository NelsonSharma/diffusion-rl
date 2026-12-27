"""Only implemented settings can reach the compiled kernels."""

from dataclasses import replace

import pytest

from diffusion_rl import DPMDAgent, DPPOAgent


@pytest.mark.parametrize("settings", [
    {"num_particles": 1}, {"num_particles": 1.5}, {"num_samples": False}, {"old_policy_update_interval": 0},
    {"additive_noise": -0.1}, {"target_kl": float("nan")}, {"ema": 1.2},
    {"temp_lr": float("inf")}, {"critic_hidden_dims": (0,)},
])
def test_invalid_dpmd(dpmd_config, settings):
    with pytest.raises(ValueError):
        replace(dpmd_config, **settings)


@pytest.mark.parametrize("settings", [
    {"num_minibatches": 0}, {"num_epochs": 1.5}, {"gamma_denoising": 1.1},
    {"critic_activation": "unknown"}, {"clip_epsilon": float("nan")},
    {"max_grad_norm": -1}, {"normalize_advantage": "false"},
])
def test_invalid_dppo(dppo_config, settings):
    with pytest.raises((TypeError, ValueError)):
        replace(dppo_config, **settings)


def test_incompatible_options(dpmd_config, dppo_config):
    with pytest.raises(TypeError, match="DPMDConfig"):
        DPMDAgent(4, 2, dppo_config, seed=0)
    with pytest.raises(TypeError, match="DPPODiffusionConfig"):
        replace(dppo_config, diffusion=dpmd_config.diffusion)
    with pytest.raises(ValueError, match="act_dim"):
        DPPOAgent(4, 1.5, dppo_config, seed=0)
    with pytest.raises(ValueError, match="lr_decay_steps"):
        replace(dpmd_config.diffusion, end_lr=0.)
    with pytest.raises(ValueError, match="end_lr"):
        replace(dpmd_config.diffusion, lr_decay_steps=2)
    for field, value in [("solver", "ddim"), ("prediction", "x0"), ("action_type", "discrete")]:
        with pytest.raises(TypeError, match=field):
            replace(dppo_config.diffusion, **{field: value})


@pytest.mark.parametrize("settings", [
    {"time_dim": 3}, {"steps": 2.5}, {"clip_sampler": "yes"},
    {"x_max": -2.}, {"x_min": float("-inf")}, {"min_logprob_denoising_std": 0.},
    {"transition_mode": "ddim"},
])
def test_invalid_diffusion(dppo_config, settings):
    with pytest.raises((TypeError, ValueError)):
        replace(dppo_config.diffusion, **settings)


@pytest.mark.parametrize("floor", [1e-50, 1e-40, 1e40])
def test_matched_floor_must_survive_float32(dppo_config, floor):
    with pytest.raises(ValueError, match="float32"):
        replace(dppo_config.diffusion, transition_mode="matched_gaussian",
                min_logprob_denoising_std=floor)
