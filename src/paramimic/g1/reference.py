"""G1 reference trajectory I/O, resampling, and human-frame alignment."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp
import torch

from paramimic.data.io import atomic_write_npz
from paramimic.geometry.skeleton import HUMAN_FPS, align_initial_heading

from .spec import JOINT_NAMES, REFERENCE_FPS


@dataclass(frozen=True)
class RobotReference:
    """A [frames, 36] trajectory with position, WXYZ root, then named joint angles."""

    qpos: np.ndarray
    fps: int


def resample_reference(
    reference: RobotReference, fps: int = REFERENCE_FPS
) -> RobotReference:
    """Interpolate joints and root rotation, holding only the last partial interval."""
    if fps == reference.fps:
        return reference
    source_times = np.arange(len(reference.qpos)) / reference.fps
    intervals = (len(reference.qpos) - 1) * fps / reference.fps
    target_times = np.minimum(
        np.arange(int(np.ceil(intervals)) + 1) / fps, source_times[-1]
    )
    states = np.stack(
        [np.interp(target_times, source_times, column) for column in reference.qpos.T],
        axis=1,
    )
    rotations = Rotation.from_quat(reference.qpos[:, [4, 5, 6, 3]])
    states[:, 3:7] = Slerp(source_times, rotations)(target_times).as_quat()[
        :, [3, 0, 1, 2]
    ]
    return RobotReference(states, fps)


def load_reference(path) -> tuple[RobotReference, float]:
    """Read a named G1 NPZ produced by retarget.py and resample it to 50 Hz."""
    with np.load(path, allow_pickle=False) as archive:
        missing = [
            key for key in ("joint_names", "qpos", "fps", "smpl_scale") if key not in archive
        ]
        if missing:
            raise ValueError(f"{path} is missing required fields: {', '.join(missing)}")
        names = tuple(archive["joint_names"].tolist())
        if len(names) != len(JOINT_NAMES) or set(names) != set(JOINT_NAMES):
            raise ValueError(f"{path} must contain the 29 named G1 joints")
        order = [*range(7), *(7 + names.index(name) for name in JOINT_NAMES)]
        states = np.asarray(archive["qpos"], dtype=np.float64)
        fps = float(archive["fps"])
        scale = float(archive["smpl_scale"])
    if (
        states.ndim != 2
        or states.shape[1] != 36
        or len(states) < 2
        or not np.isfinite(states).all()
        or not np.isfinite(fps)
        or fps <= 0
        or not np.isfinite(scale)
        or scale <= 0
        or not np.allclose(np.linalg.norm(states[:, 3:7], axis=-1), 1, atol=1e-5)
    ):
        raise ValueError(
            f"{path} requires at least two finite G1 poses at positive fps and scale"
        )
    return resample_reference(RobotReference(states[:, order], fps)), scale


def write_reference(
    path,
    qpos: np.ndarray,
    scale: float,
    fps: int = REFERENCE_FPS,
    **extra,
) -> Path:
    """Atomically save a named G1 trajectory NPZ with standard metadata."""
    return atomic_write_npz(
        path,
        qpos=qpos,
        fps=fps,
        joint_names=np.asarray(JOINT_NAMES),
        smpl_scale=scale,
        **extra,
    )


def aligned_human_positions(
    points: torch.Tensor, fps: float, scale: float, frames: int
) -> torch.Tensor:
    """Restore human meters and the 20 Hz initial-heading frame used by Task."""
    sample_frames = (
        torch.arange(frames, dtype=points.dtype, device=points.device) * fps / HUMAN_FPS
    )
    lower = sample_frames.floor().long()
    upper = (lower + 1).clamp_max(len(points) - 1)
    fraction = (sample_frames - lower)[:, None, None]
    sampled = (
        points[lower, :24] * (1 - fraction) + points[upper, :24] * fraction
    ) / scale
    return align_initial_heading(sampled)
