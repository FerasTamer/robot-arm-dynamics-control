"""Reference trajectories: (q_d, qd_d, qdd_d) as functions of time."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from arm.model import ArmModel


@dataclass(frozen=True)
class Reference:
    q: np.ndarray
    qd: np.ndarray
    qdd: np.ndarray


class Trajectory(Protocol):
    duration: float

    def __call__(self, t: float) -> Reference: ...


def _quintic(u: float) -> tuple[float, float, float]:
    """Rest-to-rest quintic time scaling s(u), s'(u), s''(u) for u in [0, 1]."""
    u = min(max(u, 0.0), 1.0)
    return (
        10 * u**3 - 15 * u**4 + 6 * u**5,
        30 * u**2 - 60 * u**3 + 30 * u**4,
        60 * u - 180 * u**2 + 120 * u**3,
    )


class QuinticSweep:
    """Joint-space moves through waypoints, each a rest-to-rest quintic of ``segment_time``."""

    def __init__(self, waypoints: Sequence[Sequence[float]], segment_time: float) -> None:
        if len(waypoints) < 2 or segment_time <= 0:
            raise ValueError("need at least two waypoints and a positive segment time")
        self.waypoints = [np.asarray(w, dtype=float) for w in waypoints]
        self.segment_time = segment_time
        self.duration = segment_time * (len(waypoints) - 1)

    def __call__(self, t: float) -> Reference:
        index = min(int(max(t, 0.0) // self.segment_time), len(self.waypoints) - 2)
        start, end = self.waypoints[index], self.waypoints[index + 1]
        s, ds, dds = _quintic((t - index * self.segment_time) / self.segment_time)
        delta, T = end - start, self.segment_time
        return Reference(start + s * delta, ds / T * delta, dds / T**2 * delta)


class CartesianCircle:
    """Tool point on a circle in the vertical plane x = centre_x, mapped to joints with IK.

    The angular speed ramps up smoothly over ``ramp_time`` so the reference starts at rest. Joint
    rates use the analytical Jacobian: qd = J^-1 xd and qdd = J^-1 (xdd - Jdot qd).
    """

    def __init__(
        self,
        model: ArmModel,
        centre: Sequence[float] = (0.45, 0.0, 0.45),
        radius: float = 0.15,
        period: float = 2.0,
        laps: float = 3.0,
        ramp_time: float = 1.0,
    ) -> None:
        if radius <= 0 or period <= 0 or laps <= 0 or ramp_time < 0:
            raise ValueError("radius, period and laps must be positive; ramp_time non-negative")
        self.model = model
        self.centre = np.asarray(centre, dtype=float)
        self.radius = radius
        self.omega = 2 * math.pi / period
        self.ramp_time = ramp_time
        # Angle covered during the ramp is omega * ramp_time / 2.
        self.duration = ramp_time + (2 * math.pi * laps - self.omega * ramp_time / 2) / self.omega
        for t in np.linspace(0.0, self.duration, 200):
            model.inverse_kinematics(self.position(t))  # fail early if any point is unreachable

    def _phase(self, t: float) -> tuple[float, float, float]:
        """Angle, angular speed and angular acceleration along the circle."""
        if self.ramp_time > 0 and t < self.ramp_time:
            u = max(t, 0.0) / self.ramp_time
            integral = 2.5 * u**4 - 3 * u**5 + u**6  # integral of the quintic s(u) from 0 to u
            s, ds, _ = _quintic(u)
            return self.omega * self.ramp_time * integral, self.omega * s, self.omega * ds / self.ramp_time
        return self.omega * (self.ramp_time / 2 + t - self.ramp_time), self.omega, 0.0

    def cartesian(self, t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        phi, rate, accel = self._phase(t)
        r = self.radius
        direction = np.array([0.0, math.cos(phi), math.sin(phi)])
        tangent = np.array([0.0, -math.sin(phi), math.cos(phi)])
        return self.centre + r * direction, r * rate * tangent, r * accel * tangent - r * rate**2 * direction

    def position(self, t: float) -> np.ndarray:
        return self.cartesian(t)[0]

    def __call__(self, t: float) -> Reference:
        x, xd, xdd = self.cartesian(t)
        q = self.model.inverse_kinematics(x)
        j = self.model.jacobian(q)
        qd = np.linalg.solve(j, xd)
        qdd = np.linalg.solve(j, xdd - self.model.jacobian_dot_times(q, qd, qd))
        return Reference(q, qd, qdd)


DEFAULT_SWEEP = (
    (0.0, 0.3, -0.8),
    (1.4, 0.9, -1.6),
    (-0.9, 0.4, -0.4),
    (0.6, 1.1, -2.0),
    (0.0, 0.3, -0.8),
)
