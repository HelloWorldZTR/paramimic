"""Inject numeric commands through adaptive normalization of full-state features."""

import torch
from torch import nn

from paramimic.backbones.diffusion import MOTION_DIM

from .base import ResidualAdapter, build_residual_mlp


class WholeBodyAdaLNLayer(nn.Module):
    """Normalize projected state before condition-dependent scale and shift."""

    def __init__(self, backbone_width, condition_width, hidden_widths):
        super().__init__()
        self.hidden_norm = nn.LayerNorm(backbone_width)
        self.state_projection = nn.Linear(
            MOTION_DIM + backbone_width, hidden_widths[0]
        )
        self.state_norm = nn.LayerNorm(hidden_widths[0], elementwise_affine=False)
        self.condition_affine = nn.Linear(2 * condition_width, 2 * hidden_widths[0])
        self.edit = build_residual_mlp(
            (*hidden_widths, backbone_width), leading_activation=True
        )

    def forward(self, hidden, motion, commands, time_features):
        """Return per-frame edits [batch, frames, backbone_width]."""
        state = torch.cat([motion, self.hidden_norm(hidden)], dim=-1)
        normalized_state = self.state_norm(self.state_projection(state))
        scale, shift = self.condition_affine(
            torch.cat([commands, time_features], dim=-1)
        ).chunk(2, dim=-1)
        conditioned = (1 + scale[:, None]) * normalized_state + shift[:, None]
        return self.edit(conditioned)


class WholeBodyAdaLNControl(ResidualAdapter):
    """Keep full-state residual injection while adapting feature normalization."""

    def _build_layer(self, backbone_width, condition_width, hidden_widths):
        return WholeBodyAdaLNLayer(backbone_width, condition_width, hidden_widths)
