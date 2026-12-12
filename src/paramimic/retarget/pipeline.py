"""Compose GMR, optional grounding and optional parameter-aware refinement."""

from pathlib import Path

import mujoco
import numpy as np

from paramimic.g1 import resample_reference, write_reference
from paramimic.g1.geometry import G1Geometry
from paramimic.backbones.diffusion import MOTION_DIM
from paramimic.geometry.skeleton import HUMAN_FPS, Skeleton
from paramimic.tasks import get_task

from .gmr import gmr_reference
from .ground import project_reference
from .parameter_aware import refine_parameters


def validate_retarget_config(config):
    """Validate user-supplied retargeting options before loading MuJoCo models."""
    if not np.isfinite(config.scale) or config.scale <= 0:
        raise ValueError("Expected a finite positive retarget scale")
    if config.ground.enabled:
        if not config.robot.collision_xml:
            raise ValueError(
                "Ground requires robot.collision_xml with G1 sole capsules"
            )
        if config.ground.ik_attempts < 1:
            raise ValueError("ground.ik_attempts must be positive")
        if config.ground.ik_projection_iterations < 1:
            raise ValueError("ground.ik_projection_iterations must be positive")
        if config.ground.projection_iterations < 1:
            raise ValueError("ground.projection_iterations must be positive")
    if config.pa.enabled:
        if config.task is None or config.command is None:
            raise ValueError(
                "PA requires task and command in the task's physical units"
            )
        if config.pa.iterations < 1:
            raise ValueError("pa.iterations must be positive")
        if config.pa.maximum_joint_change_rad < 0:
            raise ValueError("pa.maximum_joint_change_rad must be non-negative")
        if config.pa.acceleration_scale_rad_s2 <= 0 or config.pa.jerk_scale_rad_s3 <= 0:
            raise ValueError(
                "pa.acceleration_scale_rad_s2 and pa.jerk_scale_rad_s3 must be positive"
            )


def retarget_motion(motion, skeleton, config):
    """Retarget one 20 Hz human motion to a 50 Hz named G1 reference."""
    motion = np.asarray(motion, dtype=np.float32)
    if motion.ndim != 2 or motion.shape[1] != MOTION_DIM or len(motion) < 2:
        raise ValueError(
            f"Expected at least two frames of [frames, {MOTION_DIM}] motion"
        )
    if not np.isfinite(motion).all():
        raise ValueError("Expected finite motion input")
    validate_retarget_config(config)

    if config.pa.enabled:
        task = get_task(config.task)
        command = np.asarray(config.command, dtype=float).reshape(-1)
        if command.shape != (task.dimensions,) or not np.isfinite(command).all():
            raise ValueError(
                f"{task.name} requires {task.dimensions} finite command values"
            )
        if not all(
            lower - 1e-6 <= value <= upper + 1e-6
            for value, (lower, upper) in zip(command, task.bounds)
        ):
            raise ValueError(
                f"Command {command.tolist()} is outside {task.name} bounds {task.bounds}"
            )

    collision = None
    endpoints = ()
    if config.ground.enabled:
        collision_path = Path(config.robot.collision_xml).expanduser().resolve()
        collision = G1Geometry(mujoco.MjModel.from_xml_path(str(collision_path)))
        endpoints = collision.sole_endpoints()

    native_reference, native = gmr_reference(
        motion,
        skeleton,
        config.robot.gmr_xml,
        config.scale,
        config.ground,
        collision,
        endpoints,
    )
    reference = resample_reference(native_reference)
    if config.ground.enabled:
        reference = project_reference(reference, collision, endpoints, config.ground)

    if config.pa.enabled:
        geometry = collision if collision is not None else native
        reference = refine_parameters(
            reference,
            geometry,
            endpoints,
            task,
            command,
            config.scale,
            len(motion),
            config.pa,
            config.ground,
        )
        if config.ground.enabled:
            reference = project_reference(
                reference, collision, endpoints, config.ground
            )
    return reference


def run(config):
    """Read a ParaMimic motion NPZ and write the final G1 reference NPZ."""
    with np.load(config.motion, allow_pickle=False) as archive:
        if float(archive["fps"]) != HUMAN_FPS:
            raise ValueError("Expected a 20 Hz human motion")
        motion = archive["motion"]
    skeleton = Skeleton(config.skeleton)
    reference = retarget_motion(motion, skeleton, config)
    return write_reference(
        config.output, reference.qpos, config.scale, fps=reference.fps
    )
