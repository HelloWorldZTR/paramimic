"""Frame queries attend to task and value tokens before each residual readout."""

import torch
from torch import nn

from paramimic.backbones.diffusion import MOTION_DIM
from paramimic.tasks import TASK_NAMES

from .base import ResidualAdapter, encode_command_inputs
from .mlp import WholeBodyMLPLayer


class WholeBodyCommandTokens(nn.Module):
    """Encode task identity and normalized control values as two distinct tokens."""

    def __init__(self, hidden_width: int, condition_width: int):
        super().__init__()
        self.task_encoder = nn.Sequential(
            nn.Linear(len(TASK_NAMES), hidden_width),
            nn.SiLU(),
            nn.Linear(hidden_width, condition_width),
        )
        self.value_encoder = nn.Sequential(
            nn.Linear(3, hidden_width),
            nn.SiLU(),
            nn.Linear(hidden_width, condition_width),
        )

    def forward(
        self, task_indices: torch.Tensor, commands: torch.Tensor
    ) -> torch.Tensor:
        """Return [batch, 2, width], shared across frames and injection layers."""
        task_features, values = encode_command_inputs(task_indices, commands)
        return torch.stack(
            [self.task_encoder(task_features), self.value_encoder(values)], dim=1
        )


class WholeBodyCrossAttentionMLPLayer(WholeBodyMLPLayer):
    """Let each frame read command tokens before its independent residual MLP."""

    def __init__(self, backbone_width, condition_width, hidden_widths, attention_heads):
        super().__init__(backbone_width, condition_width, hidden_widths)
        self.attention_heads = attention_heads
        self.head_width = condition_width // attention_heads
        # Bias-free attention projections avoid an ineffective shared key bias.
        self.query = nn.Linear(
            MOTION_DIM + backbone_width + condition_width, condition_width, bias=False
        )
        self.key = nn.Linear(condition_width, condition_width, bias=False)
        self.value = nn.Linear(condition_width, condition_width, bias=False)
        self.attention_output = nn.Linear(condition_width, condition_width, bias=False)

    def _split_heads(self, tensor: torch.Tensor) -> torch.Tensor:
        batch_size, length, _ = tensor.shape
        return tensor.reshape(
            batch_size, length, self.attention_heads, self.head_width
        ).transpose(1, 2)

    def attend_commands(
        self, state: torch.Tensor, commands: torch.Tensor
    ) -> torch.Tensor:
        """Read only the two command tokens; never mix motion frames or samples."""
        batch_size, frames, _ = state.shape
        attended = torch.nn.functional.scaled_dot_product_attention(
            self._split_heads(self.query(state)),
            self._split_heads(self.key(commands)),
            self._split_heads(self.value(commands)),
            dropout_p=0.0,
        )
        attended = attended.transpose(1, 2).reshape(batch_size, frames, -1)
        return self.attention_output(attended)

    def forward(self, hidden, motion, commands, time_features):
        """Fuse normalized noisy state and attended command content into a 512-D edit."""
        state = torch.cat(
            [
                motion,
                self.hidden_norm(hidden),
                time_features[:, None].expand(-1, motion.shape[1], -1),
            ],
            dim=-1,
        )
        attended = self.attend_commands(state, commands)
        return self.edit(torch.cat([state, attended], dim=-1))


class WholeBodyCrossAttentionMLPControl(ResidualAdapter):
    """Whole-body residual MLP with state-to-command cross attention at each layer."""

    def __init__(
        self,
        base,
        backbone_width,
        injection_layers,
        condition_width,
        command_hidden_width,
        residual_hidden_widths,
        attention_heads,
    ):
        if type(attention_heads) is not int or attention_heads < 1:
            raise ValueError("attention_heads must be a positive integer")
        self.attention_heads = attention_heads
        super().__init__(
            base,
            backbone_width,
            injection_layers,
            condition_width,
            command_hidden_width,
            residual_hidden_widths,
        )

    def _build_command_encoder(self, hidden_width, condition_width):
        if condition_width % self.attention_heads:
            raise ValueError("condition_width must be divisible by attention_heads")
        return WholeBodyCommandTokens(hidden_width, condition_width)

    def _build_layer(self, backbone_width, condition_width, hidden_widths):
        return WholeBodyCrossAttentionMLPLayer(
            backbone_width, condition_width, hidden_widths, self.attention_heads
        )
