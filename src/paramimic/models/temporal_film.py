"""Add local temporal context to command-modulated whole-body residual adapters."""

import torch
from torch import nn

from paramimic.backbones.diffusion import MOTION_DIM

from .base import ResidualAdapter, build_residual_mlp


class WholeBodyTemporalFiLMLayer(nn.Module):
    """Mix neighboring modulated features with a depthwise temporal residual."""

    def __init__(self, backbone_width, condition_width, hidden_widths):
        super().__init__()
        self.hidden_norm = nn.LayerNorm(backbone_width)
        self.state_projection = nn.Linear(
            MOTION_DIM + backbone_width, hidden_widths[0]
        )
        self.modulation = nn.Linear(2 * condition_width, 2 * hidden_widths[0])
        self.edit = build_residual_mlp(
            (*hidden_widths, backbone_width), leading_activation=True
        )
        self.temporal = nn.Conv1d(
            hidden_widths[0],
            hidden_widths[0],
            kernel_size=3,
            groups=hidden_widths[0],
            bias=True,
        )
        nn.init.zeros_(self.temporal.weight)
        nn.init.zeros_(self.temporal.bias)

    def mix_temporal(self, features, mask):
        """Add local context using the contiguous valid prefix of each sequence."""
        safe_features = features.masked_fill(~mask[..., None], 0)
        last_valid_index = (mask.sum(dim=1) - 1).clamp_min(0)
        frame_indices = torch.arange(
            -1, features.shape[1] + 1, device=features.device
        ).clamp_min(0)
        selected_frames = torch.minimum(frame_indices[None], last_valid_index[:, None])
        extended = safe_features.gather(
            1, selected_frames[..., None].expand(-1, -1, features.shape[-1])
        )
        temporal_residual = self.temporal(extended.transpose(1, 2)).transpose(1, 2)
        return (safe_features + temporal_residual).masked_fill(~mask[..., None], 0)

    def forward(self, hidden, motion, commands, time_features, mask):
        """Modulate each frame, mix its immediate neighbors, then emit an edit."""
        state = torch.cat([motion, self.hidden_norm(hidden)], dim=-1)
        features = self.state_projection(state)
        scale, shift = self.modulation(
            torch.cat([commands, time_features], dim=-1)
        ).chunk(2, dim=-1)
        conditioned = (1 + scale[:, None]) * features + shift[:, None]

        # Insert temporal context after the first activation and before the next linear layer.
        edit_modules = iter(self.edit)
        first_activation = next(edit_modules)
        features = self.mix_temporal(first_activation(conditioned), mask)
        for module in edit_modules:
            features = module(features)
        return features.masked_fill(~mask[..., None], 0)


class WholeBodyTemporalFiLMControl(ResidualAdapter):
    """Retain FiLM conditioning and add independent local context at every layer."""

    def _build_layer(self, backbone_width, condition_width, hidden_widths):
        return WholeBodyTemporalFiLMLayer(
            backbone_width, condition_width, hidden_widths
        )

    def _apply_layer(self, layer_index, hidden, motion, commands, time_features, mask):
        return self.layers[layer_index](hidden, motion, commands, time_features, mask)
