"""Timestamp-aligned pelvis failures and clip completion checks for tracker rollouts.

mjlab 1.1.1 checks failures before refreshing derived link poses. Read the free
joint directly so labels describe the full control step and its next reference.
"""

import torch

from paramimic.tracking.supermimic.kinematics.rotations import quat_apply_inverse


def reference_finished(environment):
    """Stop once the environment reaches the last control transition of its clip."""
    command = environment.command_manager.get_term("motion")
    # N frames describe N-1 controls. Termination runs before the command advances.
    return command.time_steps >= command.ends[command.clip_ids] - 2


def next_root_reference(environment, command_name):
    """Return the pelvis target at the end of the current control interval."""
    command = environment.command_manager.get_term(command_name)
    pelvis_index = environment.scene["robot"].body_names.index("pelvis")
    target_frames = torch.minimum(
        command.time_steps + 1, command.ends[command.clip_ids] - 1
    )
    return (
        command.motion._body_pos_w[target_frames, pelvis_index],
        command.motion._body_quat_w[target_frames, pelvis_index],
    )


def post_step_anchor_height(environment, command_name, threshold):
    """Compare current pelvis height to the reference at the same timestamp."""
    reference_position, _ = next_root_reference(environment, command_name)
    current_height = (
        environment.sim.data.qpos[:, 2] - environment.scene.env_origins[:, 2]
    )
    return (reference_position[:, 2] - current_height).abs() > threshold


def post_step_anchor_orientation(environment, asset_cfg, command_name, threshold):
    """Compare projected gravity using the post-integration root quaternion."""
    del asset_cfg  # Retain the existing mjlab termination-manager signature.
    _, reference_quaternion = next_root_reference(environment, command_name)
    current_quaternion = environment.sim.data.qpos[:, 3:7]
    gravity = current_quaternion.new_tensor([0.0, 0.0, -1.0]).expand(
        current_quaternion.shape[0], -1
    )
    reference_gravity = quat_apply_inverse(reference_quaternion, gravity)
    current_gravity = quat_apply_inverse(current_quaternion, gravity)
    return (reference_gravity[:, 2] - current_gravity[:, 2]).abs() > threshold
