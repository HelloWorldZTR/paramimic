# Adapted from FrankenMotion (https://huggingface.co/Coral79/frankenmotion)
# Copyright (c) 2026 Chuqiao Li
# Licensed for non-commercial research use only (see licenses/FrankenMotion.txt).
# Module attribute names (tx_embedding, skel_embedding, registers, sequence_pos_encoding,
# timestep_encoder, seqTransEncoder, to_skel_layer) match official frankenmotion.ckpt keys.

"""Frozen FrankenMotion transformer denoiser and official checkpoint loader."""

from pathlib import Path

from einops import repeat
import numpy as np
import torch
from torch import nn

from paramimic.data.io import file_sha256


class PositionalEncoding(nn.Module):
    """Absolute sinusoidal positional encoding table."""

    def __init__(self, width, dropout=0.1, max_length=5000, batch_first=False):
        super().__init__()
        self.batch_first = batch_first
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_length, width)
        position = torch.arange(0, max_length, dtype=torch.float).unsqueeze(1)
        frequency = torch.exp(
            torch.arange(0, width, 2).float() * (-np.log(10000.0) / width)
        )
        pe[:, 0::2] = torch.sin(position * frequency)
        pe[:, 1::2] = torch.cos(position * frequency)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, features):
        if self.batch_first:
            features = features + self.pe.permute(1, 0, 2)[:, : features.shape[1], :]
        else:
            features = features + self.pe[: features.shape[0], :]
        return self.dropout(features)


class TimestepEmbedder(nn.Module):
    """Project the position-table entry for each sampled diffusion step."""

    def __init__(self, dim, sequence_pos_encoder):
        super().__init__()
        self.sequence_pos_encoder = sequence_pos_encoder
        self.time_embed = nn.Sequential(
            nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim)
        )

    def forward(self, timesteps):
        return self.time_embed(self.sequence_pos_encoder.pe[timesteps.int()][..., 0, :])


class TransformerDenoiser(nn.Module):
    """Frozen FrankenMotion transformer. Prefix tokens condition trailing motion frames."""

    def __init__(
        self,
        nfeats: int,
        tx_dim: int,
        latent_dim: int = 512,
        ff_size: int = 2048,
        num_layers: int = 8,
        num_heads: int = 8,
        dropout: float = 0.1,
        nb_registers: int = 2,
        activation: str = "gelu",
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.nb_registers = nb_registers

        self.tx_embedding = nn.Sequential(
            nn.Linear(tx_dim, 2 * latent_dim),
            nn.GELU(),
            nn.Linear(2 * latent_dim, latent_dim),
            nn.LayerNorm(latent_dim),
        )
        self.skel_embedding = nn.Linear(nfeats, latent_dim)
        if nb_registers > 0:
            self.registers = nn.Parameter(torch.randn(nb_registers, latent_dim))

        self.sequence_pos_encoding = PositionalEncoding(
            latent_dim, dropout, batch_first=True
        )
        self.timestep_encoder = TimestepEmbedder(latent_dim, self.sequence_pos_encoding)

        seq_trans_encoder_layer = nn.TransformerEncoderLayer(
            d_model=latent_dim,
            nhead=num_heads,
            dim_feedforward=ff_size,
            dropout=dropout,
            norm_first=True,
            activation=activation,
            batch_first=True,
        )
        self.seqTransEncoder = nn.TransformerEncoder(
            seq_trans_encoder_layer, num_layers=num_layers
        )
        self.to_skel_layer = nn.Linear(latent_dim, nfeats)

    def forward(self, motion, conditioning, timesteps):
        device = motion.device
        frame_mask = conditioning["mask"].to(device)
        batch_size = motion.shape[0]

        # Prefix tokens stay outside the motion residual adapters.
        time_token = self.timestep_encoder(timesteps)
        prefix = time_token[:, None]
        prefix_mask = torch.ones((batch_size, 1), dtype=torch.bool, device=device)

        if "tx" in conditioning:
            tx_emb = self.tx_embedding(conditioning["tx"]["x"])
            prefix = torch.cat((prefix, tx_emb), 1)
            prefix_mask = torch.cat((prefix_mask, conditioning["tx"]["mask"]), 1)

        if self.nb_registers > 0:
            registers = repeat(
                self.registers,
                "tokens width -> batch_size tokens width",
                batch_size=batch_size,
            )
            registers_mask = torch.ones(
                (batch_size, self.nb_registers), dtype=torch.bool, device=device
            )
            prefix = torch.cat((prefix, registers), 1)
            prefix_mask = torch.cat((prefix_mask, registers_mask), 1)

        motion = self.skel_embedding(motion)
        prefix_length = prefix.shape[1]
        sequence = self.sequence_pos_encoding(torch.cat((prefix, motion), 1))
        valid_tokens = torch.cat((prefix_mask, frame_mask), 1)
        encoded = self.seqTransEncoder(sequence, src_key_padding_mask=~valid_tokens)
        return self.to_skel_layer(encoded[:, prefix_length:])


def load_official_backbone(
    checkpoint, denoiser, schedule, timesteps=100, expected_sha256=None
):
    """Load and freeze the official denoiser with its normalization buffers."""
    checkpoint = Path(checkpoint).expanduser().resolve()
    digest = file_sha256(checkpoint)
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError(f"Backbone SHA256 mismatch: {checkpoint}")
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)["state_dict"]
    denoiser.load_state_dict(
        {
            name.removeprefix("denoiser."): value
            for name, value in state.items()
            if name.startswith("denoiser.")
        },
        strict=True,
    )
    denoiser.requires_grad_(False)
    return dict(
        denoiser=denoiser,
        injection_layers=denoiser.seqTransEncoder.layers,
        backbone_width=denoiser.latent_dim,
        mean=state["motion_normalizer.mean"],
        std=state["motion_normalizer.std"],
        text_mean=state["text_normalizer.mean"],
        text_std=state["text_normalizer.std"],
        alphas=(1 - schedule(timesteps)).cumprod(0).float(),
        sha256=digest,
    )
