"""Bind the MuJoCo trajectory FK, reverse derivatives and sparse direction solve."""

import ctypes

import mujoco
import numpy as np

from .build import load_library

_ADDRESS = ctypes.c_size_t
_COUNT = ctypes.c_int
_POINTER = ctypes.c_void_p
_SCALAR = ctypes.c_double


class NativeGeometry:
    """Evaluate the selected G1 points without constructing dense Jacobians."""

    def __init__(self, geometry, endpoints, settings):
        self.model = geometry.model
        self.data = mujoco.MjData(self.model)
        self.root_address = geometry.root_address
        library = load_library(settings)
        self.forward = library.trajectory_points
        self.forward.restype = None
        self.forward.argtypes = [
            _ADDRESS,
            _ADDRESS,
            _POINTER,
            _COUNT,
            _COUNT,
            _POINTER,
            _POINTER,
            _COUNT,
            _POINTER,
            _POINTER,
            _COUNT,
            _POINTER,
            _POINTER,
            _POINTER,
        ]
        self.reverse = library.trajectory_pullback
        self.reverse.restype = None
        self.reverse.argtypes = [
            _ADDRESS,
            _COUNT,
            _POINTER,
            _POINTER,
            _COUNT,
            _POINTER,
            _POINTER,
            _POINTER,
            _POINTER,
            _POINTER,
        ]
        self.direction_step = library.gauss_newton_step
        self.direction_step.restype = _COUNT
        self.direction_step.argtypes = [
            _ADDRESS,
            _COUNT,
            _POINTER,
            _POINTER,
            _COUNT,
            _POINTER,
            _POINTER,
            _POINTER,
            _POINTER,
            _POINTER,
            _POINTER,
            _COUNT,
            _POINTER,
            _POINTER,
            _SCALAR,
            _SCALAR,
            _SCALAR,
            _SCALAR,
            _SCALAR,
            _SCALAR,
            _SCALAR,
            _POINTER,
        ]
        self.joint_ids = np.ascontiguousarray(geometry.joint_ids, dtype=np.int32)
        self.bodies = np.ascontiguousarray(geometry.human_body_ids, dtype=np.int32)
        self.sole_bodies = np.array([body for body, _, _ in endpoints], dtype=np.int32)
        self.local_points = np.array(
            [point for _, point, _ in endpoints], dtype=np.float64
        )
        self.radii = np.array([radius for _, _, radius in endpoints], dtype=np.float64)
        self.point_bodies = np.concatenate((self.bodies, self.sole_bodies))

    def evaluate(self, states):
        states = np.ascontiguousarray(states, dtype=np.float64)
        frames = len(states)
        self.positions = np.empty((frames, len(self.point_bodies), 3))
        self.axes = np.empty((frames, len(self.joint_ids), 3))
        self.anchors = np.empty_like(self.axes)
        self.forward(
            self.model._address,
            self.data._address,
            states.ctypes.data,
            frames,
            self.root_address,
            self.joint_ids.ctypes.data,
            self.bodies.ctypes.data,
            len(self.bodies),
            self.sole_bodies.ctypes.data,
            self.local_points.ctypes.data,
            len(self.sole_bodies),
            self.positions.ctypes.data,
            self.axes.ctypes.data,
            self.anchors.ctypes.data,
        )
        return self.positions

    def pullback(self, point_gradient):
        point_gradient = np.ascontiguousarray(point_gradient)
        gradient = np.empty((len(point_gradient), len(self.joint_ids)))
        self.reverse(
            self.model._address,
            len(point_gradient),
            self.joint_ids.ctypes.data,
            self.point_bodies.ctypes.data,
            len(self.point_bodies),
            self.positions.ctypes.data,
            self.axes.ctypes.data,
            self.anchors.ctypes.data,
            point_gradient.ctypes.data,
            gradient.ctypes.data,
        )
        return gradient

    def solve_direction(
        self, gradient, command_jacobians, active, contact, curvatures, damping, margin
    ):
        gradient = np.ascontiguousarray(gradient)
        direction = np.empty_like(gradient)
        status = self.direction_step(
            self.model._address,
            len(self.positions),
            self.joint_ids.ctypes.data,
            self.point_bodies.ctypes.data,
            len(self.point_bodies),
            self.positions.ctypes.data,
            self.axes.ctypes.data,
            self.anchors.ctypes.data,
            contact.ctypes.data,
            self.radii.ctypes.data,
            command_jacobians.ctypes.data,
            len(command_jacobians),
            gradient.ctypes.data,
            active.ctypes.data,
            *curvatures,
            damping,
            margin,
            direction.ctypes.data,
        )
        if status or not np.isfinite(direction).all():
            raise RuntimeError("Native PA sparse factorization failed")
        return direction
