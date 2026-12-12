"""Shared command encoding, residual MLP builders, and frozen-backbone hooks."""

import math

import torch
from torch import nn

from paramimic.backbones.diffusion import MOTION_DIM
from paramimic.tasks import TASK_NAMES, normalized_commands


def encode_command_inputs(
    task_indices: torch.Tensor, commands: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (one_hot_task, normalized_command_values) with matching dtype/device."""
    values = normalized_commands(commands, task_indices)
    task_features = torch.nn.functional.one_hot(task_indices, len(TASK_NAMES)).to(
        values
    )
    return task_features, values


def build_residual_mlp(
    widths: tuple[int, ...], *, leading_activation: bool = False
) -> nn.Sequential:
    """Build a SiLU MLP whose final linear readout is zero-initialized."""
    modules = []
    for layer_index, (input_width, output_width) in enumerate(
        zip(widths[:-1], widths[1:])
    ):
        if leading_activation:
            modules.extend([nn.SiLU(), nn.Linear(input_width, output_width)])
        else:
            modules.append(nn.Linear(input_width, output_width))
            if layer_index < len(widths) - 2:
                modules.append(nn.SiLU())
    mlp = nn.Sequential(*modules)
    nn.init.zeros_(mlp[-1].weight)
    nn.init.zeros_(mlp[-1].bias)
    return mlp


class WholeBodyCommandEncoder(nn.Module):
    """Encode task identity and physical commands with Linear, SiLU, Linear."""

    def __init__(self, hidden_width: int, condition_width: int):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(len(TASK_NAMES) + 3, hidden_width),
            nn.SiLU(),
            nn.Linear(hidden_width, condition_width),
        )

    def forward(self, task_indices, commands):
        """Normalize the three command slots with the current task-owned ranges."""
        task_features, values = encode_command_inputs(task_indices, commands)
        return self.encoder(torch.cat([task_features, values], dim=-1))


class ResidualAdapter(nn.Module):
    """Inject dense state-aware residual edits into each target backbone layer.

    Command and time encoders use Linear, SiLU, Linear and are shared across
    all injection layers. Each target layer receives its own unshared residual
    branch with identical configured hidden widths.
    """

    def __init__(
        self,
        base,
        backbone_width,
        injection_layers,
        condition_width,
        command_hidden_width,
        residual_hidden_widths,
    ):
        super().__init__()
        for name, width in (
            ("condition_width", condition_width),
            ("command_hidden_width", command_hidden_width),
        ):
            if type(width) is not int or width < 1:
                raise ValueError(f"{name} must be a positive integer")
        try:
            hidden_widths = tuple(residual_hidden_widths)
        except TypeError as error:
            raise ValueError(
                "residual_hidden_widths must be a nonempty sequence of positive integers"
            ) from error
        if not hidden_widths or any(
            type(width) is not int or width < 1 for width in hidden_widths
        ):
            raise ValueError(
                "residual_hidden_widths must be a nonempty sequence of positive integers"
            )
        self.base = base.requires_grad_(False).eval()
        self.condition_width = condition_width
        self.residual_hidden_widths = hidden_widths
        self.command_hidden_width = command_hidden_width
        self.commands = self._build_command_encoder(
            command_hidden_width, condition_width
        )
        self.time_encoder = nn.Sequential(
            nn.Linear(condition_width, condition_width),
            nn.SiLU(),
            nn.Linear(condition_width, condition_width),
        )
        self.register_buffer(
            "time_frequencies",
            torch.exp(
                -math.log(10000)
                * torch.arange((condition_width + 1) // 2)
                / condition_width
                * 2
            ),
        )
        self.layers = nn.ModuleList(
            self._build_layer(backbone_width, condition_width, hidden_widths)
            for _ in injection_layers
        )
        self.condition = None
        self.handles = [
            layer.register_forward_hook(self.make_hook(layer_index))
            for layer_index, layer in enumerate(injection_layers)
        ]

    def _build_command_encoder(self, hidden_width, condition_width):
        """Construct the command module directly, before any backbone hooks exist."""
        return WholeBodyCommandEncoder(hidden_width, condition_width)

    def _build_layer(self, backbone_width, condition_width, hidden_widths):
        """Construct one independent residual branch for a backbone layer."""
        raise NotImplementedError

    def _apply_layer(self, layer_index, hidden, motion, commands, time_features, mask):
        """Evaluate one residual layer and mask invalid frames."""
        return self.layers[layer_index](
            hidden, motion, commands, time_features
        ).masked_fill(~mask[..., None], 0)

    def make_hook(self, layer_index):
        """Edit trailing motion tokens only, retaining prefix and padding values."""

        def apply_residual(module, arguments, output):
            # Hooks stay dormant when the shared frozen backbone is invoked directly.
            if self.condition is None:
                return output
            motion, commands, time_features, mask = self.condition
            frames = motion.shape[1]
            hidden = output[:, -frames:].masked_fill(~mask[..., None], 0)
            residual = self._apply_layer(
                layer_index, hidden, motion, commands, time_features, mask
            )
            return output + torch.nn.functional.pad(
                residual, (0, 0, output.shape[1] - frames, 0)
            )

        return apply_residual

    def forward(self, motion, conditioning, timesteps):
        """Denoise with temporary command/state conditions and exception-safe hooks.

        Motion contains 205 normalized noisy channels and 408 local text channels.
        Only the former enter the adapter directly; text remains in the backbone.
        """
        self.condition = None
        try:
            task_indices, commands = conditioning["task_control"]
            mask = conditioning["mask"].bool()
            safe_motion = motion[..., :MOTION_DIM].masked_fill(~mask[..., None], 0)
            angles = timesteps.to(motion)[:, None] * self.time_frequencies[None]
            time_features = torch.cat([angles.sin(), angles.cos()], dim=-1)[
                ..., : self.condition_width
            ]
            self.condition = (
                safe_motion,
                self.commands(task_indices, commands),
                self.time_encoder(time_features),
                mask,
            )
            return self.base(motion, conditioning, timesteps)
        finally:
            self.condition = None

    def train(self, mode=True):
        """Train adapter parameters while keeping the official backbone in eval mode."""
        super().train(mode)
        self.base.eval()
        return self
