"""Check the installed package in a fresh interpreter without optional imports."""

import subprocess
import sys


def test_isolated_import():
    subprocess.run(
        [
            sys.executable, "-I", "-c",
            """
import sys
import diffusion_rl
from diffusion_rl.networks import Network

assert Network('mlp', (4,), 'relu').build(2).output_dim == 2

assert set(diffusion_rl.__all__) == {
    "ActionBounds", "AdamConfig", "Batch", "RolloutBatch", "DPMDAgent", "DPPOAgent",
    "ArgmaxDecoder", "OrdinalBins", "DecodedDPPOAgent", "DecodedDPPOConfig",
    "DPMDConfig", "DPMDDiffusionConfig", "DPPOConfig", "DPPODiffusionConfig",
    "OffPolicyDiffusionConfig", "DACERAgent", "DACERConfig", "QVPOAgent", "QVPOConfig",
    "QSMAgent", "QSMConfig", "SDACAgent", "SDACConfig", "IDEMAgent", "IDEMConfig",
}
excluded = {
    "flowrl", "gym", "gymnasium", "mujoco", "dm_control", "isaaclab",
    "hydra", "omegaconf", "wandb", "tensorboardX", "matplotlib",
    "distrax", "sklearn", "data_structure",
}
assert not excluded.intersection(sys.modules)
""",
        ],
        check=True,
    )
