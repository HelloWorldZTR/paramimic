"""Concatenate noisy motion, hidden state, command and diffusion time at each frame."""

import torch
from torch import nn

from paramimic.backbones.diffusion import MOTION_DIM

from .base import ResidualAdapter, build_residual_mlp


class WholeBodyMLPLayer(nn.Module):
    """Map noisy motion, normalized hidden state, command and time to a residual."""

    def __init__(self, backbone_width, condition_width, hidden_widths):
        super().__init__()
        self.hidden_norm = nn.LayerNorm(backbone_width)
        input_width = MOTION_DIM + backbone_width + 2 * condition_width
        self.edit = build_residual_mlp((input_width, *hidden_widths, backbone_width))

    def forward(self, hidden, motion, commands, time_features):
        """Produce [batch, frames, 512] edits without mixing frames or examples."""
        frames = motion.shape[1]
        features = torch.cat(
            [
                motion,
                self.hidden_norm(hidden),
                commands[:, None].expand(-1, frames, -1),
                time_features[:, None].expand(-1, frames, -1),
            ],
            dim=-1,
        )
        return self.edit(features)


class WholeBodyMLPControl(ResidualAdapter):
    """Inject an independent framewise residual MLP at each backbone block."""

    def _build_layer(self, backbone_width, condition_width, hidden_widths):
        return WholeBodyMLPLayer(backbone_width, condition_width, hidden_widths)
