"""Export a trained SuperMimic tracker checkpoint to a standalone TorchScript actor."""

import json
from pathlib import Path

import torch

from .supermimic.policy.nets import Policy, PolicyCfg


class ExportedActor(torch.nn.Module):
    def __init__(self, policy):
        super().__init__()
        self.encoder = policy.encoders["motion"]
        self.decoder = policy.decoder

    def forward(self, observations, goal):
        return self.decoder(self.encoder(goal), observations)


def export(config):
    saved = torch.load(
        Path(config.checkpoint).expanduser(), map_location="cpu", weights_only=True
    )
    policy_cfg = PolicyCfg(**saved["policy_cfg"])
    policy = Policy(policy_cfg)
    policy.load_state_dict(saved["policy"])
    policy.eval()
    actor = torch.jit.script(ExportedActor(policy).eval())
    output = Path(config.output).expanduser()
    output.mkdir(parents=True, exist_ok=False)
    metadata = dict(
        joint_names=saved["joint_names"], physics_timestep=saved["physics_timestep"]
    )
    torch.jit.save(
        actor,
        str(output / "policy.pt"),
        _extra_files={"robot.json": json.dumps(metadata)},
    )
    return output
