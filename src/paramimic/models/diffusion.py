"""Controlled diffusion wrapper combining a frozen backbone with a residual adapter."""

from hydra.utils import instantiate
import torch
from torch import nn

from paramimic.backbones.diffusion import (
    backbone_text_inputs,
    denormalize_motion,
    normalize_motion,
)


class ControlledDiffusion(nn.Module):
    """Train residual adapters while the supplied backbone remains frozen."""

    def __init__(self, bundle, adapter_config):
        super().__init__()
        self.denoiser = instantiate(
            adapter_config,
            base=bundle["denoiser"],
            backbone_width=bundle["backbone_width"],
            injection_layers=bundle["injection_layers"],
        )
        self.backbone_sha256 = bundle["sha256"]
        for name in ["mean", "std", "text_mean", "text_std", "alphas"]:
            self.register_buffer(name, bundle[name].clone())
        self.train(False)

    def adapter_state(self):
        """Copy adapter parameters and buffers to CPU, excluding frozen backbone weights."""
        return {
            name: value.detach().cpu().clone()
            for name, value in self.denoiser.state_dict().items()
            if not name.startswith("base.")
        }

    def load_adapter(self, state):
        expected = self.adapter_state()
        if state.keys() != expected.keys() or any(
            state[key].shape != value.shape for key, value in expected.items()
        ):
            raise ValueError("Incompatible adapter checkpoint")
        current = self.denoiser.state_dict()
        current.update(state)
        self.denoiser.load_state_dict(current)

    def inputs(self, batch):
        """Normalize a supervised batch into [batch, frames, 613] clean features."""
        local, conditioning = backbone_text_inputs(
            batch, self.mean, self.std, self.text_mean, self.text_std
        )
        clean = (
            torch.cat(
                [normalize_motion(batch["motion"], self.mean, self.std), local],
                -1,
            )
            * batch["mask"][..., None]
        )
        return clean, conditioning

    def decode(self, prediction):
        """Convert normalized denoiser output into physical [..., 205] features."""
        return denormalize_motion(prediction, self.mean, self.std)

    def predict(self, motion, conditioning, timesteps, batch):
        conditioning = dict(
            conditioning, task_control=(batch["task"], batch["quantity"])
        )
        return self.denoiser(motion, conditioning, timesteps)
