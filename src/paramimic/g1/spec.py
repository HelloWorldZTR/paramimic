"""Unitree G1 joint order, tracked body subsets, and PD calibration constants."""

import numpy as np

JOINT_NAMES = tuple(
    [
        f"{side}_{joint}_joint"
        for side in ("left", "right")
        for joint in (
            "hip_pitch",
            "hip_roll",
            "hip_yaw",
            "knee",
            "ankle_pitch",
            "ankle_roll",
        )
    ]
    + ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"]
    + [
        f"{side}_{joint}_joint"
        for side in ("left", "right")
        for joint in (
            "shoulder_pitch",
            "shoulder_roll",
            "shoulder_yaw",
            "elbow",
            "wrist_roll",
            "wrist_pitch",
            "wrist_yaw",
        )
    ]
)

HUMAN_JOINT_BODIES = (
    "pelvis",
    "left_hip_roll_link",
    "right_hip_roll_link",
    "torso_link",
    "left_knee_link",
    "right_knee_link",
    "torso_link",
    "left_ankle_roll_link",
    "right_ankle_roll_link",
    "torso_link",
    "left_ankle_roll_link",
    "right_ankle_roll_link",
    "torso_link",
    "left_shoulder_pitch_link",
    "right_shoulder_pitch_link",
    "torso_link",
    "left_shoulder_roll_link",
    "right_shoulder_roll_link",
    "left_elbow_link",
    "right_elbow_link",
    "left_wrist_yaw_link",
    "right_wrist_yaw_link",
    "left_wrist_yaw_link",
    "right_wrist_yaw_link",
)

TRACKED_BODY_NAMES = (
    "pelvis",
    "left_hip_roll_link",
    "left_knee_link",
    "left_ankle_roll_link",
    "right_hip_roll_link",
    "right_knee_link",
    "right_ankle_roll_link",
    "torso_link",
    "left_shoulder_roll_link",
    "left_elbow_link",
    "left_wrist_yaw_link",
    "right_shoulder_roll_link",
    "right_elbow_link",
    "right_wrist_yaw_link",
)

FOOT_BODY_NAMES = ("left_ankle_roll_link", "right_ankle_roll_link")

ENDPOINT_NAMES = (
    "left_ankle_roll_link",
    "right_ankle_roll_link",
    "left_wrist_yaw_link",
    "right_wrist_yaw_link",
)

REFERENCE_FPS = 50
CONTROL_TIMESTEP = 1.0 / REFERENCE_FPS

# Default mjlab Unitree G1 calibration constants, in named G1 order.
DEFAULT_POSITIONS = np.array(
    [-0.312, 0, 0, 0.669, -0.363, 0] * 2
    + [0, 0, 0]
    + [0.2, 0.2, 0, 0.6, 0, 0, 0]
    + [0.2, -0.2, 0, 0.6, 0, 0, 0]
)
ARMATURE = np.array(
    [
        0.01017752004132231,
        0.025101925,
        0.01017752004132231,
        0.025101925,
        0.00721945,
        0.00721945,
    ]
    * 2
    + [0.01017752004132231, 0.00721945, 0.00721945]
    + ([0.003609725] * 5 + [0.00425] * 2) * 2
)
EFFORT_LIMITS = np.array(
    [88, 139, 88, 139, 50, 50] * 2 + [88, 50, 50] + ([25] * 5 + [5] * 2) * 2
)
PROPORTIONAL = ARMATURE * (20 * np.pi) ** 2
DERIVATIVE = 4 * ARMATURE * 20 * np.pi
ACTION_SCALE = 0.25 * EFFORT_LIMITS / PROPORTIONAL


def control_substeps(timestep: float) -> int:
    """Validate and return the integer MuJoCo substeps per 50 Hz control step."""
    substeps = round(CONTROL_TIMESTEP / timestep) if timestep > 0 else 0
    if substeps < 1 or not np.isclose(substeps * timestep, CONTROL_TIMESTEP):
        raise ValueError("The positive physics timestep must divide the 50 Hz clock")
    return substeps
