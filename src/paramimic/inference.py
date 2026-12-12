"""Deterministic DDIM motion sampling from a trained ParaMimic adapter."""

from pathlib import Path

from hydra.utils import instantiate
import numpy as np
import torch

from paramimic.backbones.diffusion import sample_ddim
from paramimic.data.io import atomic_write_npz
from paramimic.data.text import read_task_templates, text_batch
from paramimic.geometry.skeleton import HUMAN_FPS, Skeleton
from paramimic.models.diffusion import ControlledDiffusion
from paramimic.tasks import get_task


def parse_command_values(raw_command, expected_dimensions: int) -> np.ndarray:
    """Normalize a scalar or sequence command into a 1D float32 array."""
    if isinstance(raw_command, (int, float)):
        values = np.asarray([float(raw_command)], dtype=np.float32)
    else:
        values = np.asarray(list(raw_command), dtype=np.float32).reshape(-1)
    if values.shape != (expected_dimensions,) or not np.isfinite(values).all():
        raise ValueError(
            f"Expected {expected_dimensions} finite command values, got {raw_command!r}"
        )
    return values


def load_adapter_weights(checkpoint_path: Path) -> dict[str, torch.Tensor]:
    """Load adapter tensors from a ParaMimic training checkpoint."""
    saved = torch.load(
        checkpoint_path.expanduser().resolve(), map_location="cpu", weights_only=False
    )
    if not isinstance(saved, dict) or "adapter" not in saved:
        raise ValueError(
            f"Checkpoint must contain an 'adapter' entry: {checkpoint_path}"
        )
    return saved["adapter"]


def load_model(config) -> ControlledDiffusion:
    """Load the frozen backbone and trained adapter for generation or evaluation."""
    bundle = instantiate(config.backbone)
    model = ControlledDiffusion(bundle, config.model).to(config.device)
    model.load_adapter(load_adapter_weights(Path(config.checkpoint)))
    return model.eval()


def sample_controlled(
    model: ControlledDiffusion,
    batch: dict[str, torch.Tensor],
    seeds: list[int],
    ddim_steps: int,
) -> torch.Tensor:
    """Generate 20 Hz SMPL-RIFKE motion features [batch, frames, 205] via DDIM."""
    return sample_ddim(
        lambda motion, conditioning, timesteps: model.predict(
            motion, conditioning, timesteps, batch
        ),
        model.alphas,
        model.mean,
        model.std,
        model.text_mean,
        model.text_std,
        batch,
        seeds,
        ddim_steps,
    )


def generate_motion(config, templates_path: Path) -> tuple[Path, np.ndarray]:
    """Sample one conditioned human motion clip and save it as a 20 Hz NPZ."""
    task = get_task(config.task)
    command_values = parse_command_values(config.command, task.dimensions)
    frames = int(config.frames)
    prompt_index = int(config.prompt_index)

    if config.check_bounds and not task.accepts(command_values, frames):
        raise ValueError(
            f"Request for task '{task.name}' violates task bounds "
            f"(command={command_values.tolist()}, frames={frames}, "
            f"expected bounds={task.bounds}, frame_bounds={task.frame_bounds}). "
            "Pass check_bounds=false to sample outside nominal bounds."
        )
    if frames < 2:
        raise ValueError(f"frames must be at least 2, got {frames}")
    if not 0 <= prompt_index < len(task.prompts):
        raise ValueError(
            f"prompt_index must be in [0, {len(task.prompts) - 1}], got {prompt_index}"
        )

    device = torch.device(config.device)
    model = load_model(config)
    skeleton = Skeleton(config.skeleton).to(device)
    with np.load(templates_path, allow_pickle=False) as archive:
        templates = {task.name: read_task_templates(archive, task.name)}

    batch = text_batch([task.name], templates, [frames], [prompt_index], device)
    quantity = torch.zeros((1, 3), dtype=torch.float32, device=device)
    quantity[0, : task.dimensions] = torch.from_numpy(command_values).to(device)
    batch["quantity"] = quantity

    motion = sample_controlled(model, batch, [int(config.seed)], int(config.ddim_steps))
    if not torch.isfinite(motion).all():
        raise RuntimeError("Generated motion contains non-finite values")

    with torch.inference_mode():
        canonical_joints = skeleton(motion)
        world_positions, world_rotations = skeleton.world_pose(motion)
        measured = (
            task.measure_positions(canonical_joints)[0]
            .reshape(-1)
            .detach()
            .cpu()
            .numpy()
            .astype(np.float32)
        )

    output_path = atomic_write_npz(
        config.output,
        motion=motion[0].detach().cpu().numpy().astype(np.float32),
        fps=np.float32(HUMAN_FPS),
        joints=canonical_joints[0].detach().cpu().numpy().astype(np.float32),
        world_positions=world_positions[0].detach().cpu().numpy().astype(np.float32),
        world_rotations=world_rotations[0].detach().cpu().numpy().astype(np.float32),
        task=np.asarray(task.name),
        command=command_values,
        measured=measured,
        seed=np.int64(config.seed),
        prompt_index=np.int64(prompt_index),
    )
    return output_path, measured
