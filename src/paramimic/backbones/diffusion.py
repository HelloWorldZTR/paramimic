"""Shared diffusion schedule, feature normalization, and deterministic DDIM sampling."""

import numpy as np
import torch

MOTION_DIM = 205


class CosineBetaSchedule:
    """Cosine variance schedule for diffusion training and sampling."""

    def __init__(self, offset=0.008):
        self.offset = offset

    def __call__(self, timesteps):
        steps = timesteps + 1
        grid = torch.linspace(0, timesteps, steps, dtype=torch.float64)
        alphas_cumprod = (
            torch.cos(
                ((grid / timesteps) + self.offset) / (1 + self.offset) * torch.pi * 0.5
            )
            ** 2
        )
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return torch.clip(betas, 0, 0.999)


def backbone_text_inputs(batch, mean, std, text_mean, text_std):
    """Normalize local and global prompt features for the denoiser."""
    local = (batch["local"] - mean[MOTION_DIM:]) / (std[MOTION_DIM:] + 1e-12)
    local = local * batch["local_mask"] * batch["mask"][..., None]
    text = (batch["tx"] - text_mean) / (text_std + 1e-12)
    conditioning = {
        "mask": batch["mask"],
        "tx": {
            "x": text[:, None],
            "mask": torch.ones(len(text), 1, device=text.device, dtype=torch.bool),
        },
    }
    return local, conditioning


def normalize_motion(motion: torch.Tensor, mean: torch.Tensor, std: torch.Tensor):
    """Normalize [..., 205] physical motion channels using backbone statistics."""
    return (motion - mean[:MOTION_DIM]) / (std[:MOTION_DIM] + 1e-12)


def denormalize_motion(prediction: torch.Tensor, mean: torch.Tensor, std: torch.Tensor):
    """Restore physical units for [..., 205] predicted motion channels."""
    return prediction[..., :MOTION_DIM] * (std[:MOTION_DIM] + 1e-12) + mean[:MOTION_DIM]


@torch.inference_mode()
def sample_ddim(
    predict_fn,
    alphas: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
    text_mean: torch.Tensor,
    text_std: torch.Tensor,
    batch: dict[str, torch.Tensor],
    seeds: list[int],
    steps: int,
) -> torch.Tensor:
    """Sample [batch, frames, 205] physical motion features at 20 Hz via DDIM."""
    if not 2 <= steps <= len(alphas):
        raise ValueError(f"DDIM steps must be between 2 and {len(alphas)}")
    local, conditioning = backbone_text_inputs(batch, mean, std, text_mean, text_std)
    device = local.device
    noisy_motion = torch.stack(
        [
            torch.randn(
                local.shape[1],
                MOTION_DIM,
                device=device,
                generator=torch.Generator(device=device).manual_seed(int(seed)),
            )
            for seed in seeds
        ]
    )
    timeline = np.linspace(len(alphas) - 1, 0, steps, dtype=int).tolist()
    for schedule_index, timestep in enumerate(timeline):
        prediction = predict_fn(
            torch.cat((noisy_motion, local), dim=-1),
            conditioning,
            torch.full((len(seeds),), timestep, dtype=torch.long, device=device),
        )[..., :MOTION_DIM]
        if schedule_index == len(timeline) - 1:
            break
        alpha = alphas[timestep]
        next_alpha = alphas[timeline[schedule_index + 1]]
        noise_residual = noisy_motion - alpha.sqrt() * prediction
        noisy_motion = (
            next_alpha.sqrt() * prediction
            + (1 - next_alpha).sqrt() * noise_residual / (1 - alpha).sqrt()
        )
    return denormalize_motion(prediction, mean, std)


def sample_backbone(backbone, batch, seeds, steps):
    """Sample physical motion features [batch, frames, 205] from the frozen backbone."""
    return sample_ddim(
        backbone["denoiser"],
        backbone["alphas"],
        backbone["mean"],
        backbone["std"],
        backbone["text_mean"],
        backbone["text_std"],
        batch,
        seeds,
        steps,
    )
