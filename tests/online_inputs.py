"""Synthetic settings shared by source replay and restart tests."""

from diffusion_rl import DACERConfig, IDEMConfig, OffPolicyDiffusionConfig, QSMConfig, QVPOConfig, SDACConfig


def config(cls, **changes):
    """Static options for the fixed-key comparison. No environment parameters."""
    diffusion = OffPolicyDiffusionConfig(
        hidden_dims=(8,), activation="mish", lr=.001, time_dim=4, steps=2,
        clip_sampler=True, x_min=-1., x_max=1.,
    )
    options = dict(critic_hidden_dims=(8,), critic_activation="elu", critic_lr=.001,
                   discount=.9, ema=.1, diffusion=diffusion)
    options.update({
        QSMConfig: dict(num_samples=2, temp=.7),
        IDEMConfig: dict(num_samples=2, temp=.7, num_reverse_samples=4),
        SDACConfig: dict(num_samples=2, temp=.7, num_reverse_samples=4, critic_ensemble_size=3),
        QVPOConfig: dict(num_behavior_samples=2, num_evaluate_samples=3, num_train_samples=4,
                         entropy_coef=.01, clip_grad_norm=1.),
        DACERConfig: dict(entropy_num_samples=16, alpha_lr=.001, update_actor_every=2,
                          update_alpha_every=3, noise_scaler=.1, reward_scale=1.5),
    }[cls])
    options.update(changes)
    return cls(**options)
