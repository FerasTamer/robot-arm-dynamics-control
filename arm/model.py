"""Rigid-body model of a 3-DOF RRR arm: kinematics and dynamics, written from first principles.

Joint 1 (base yaw) turns about the world z axis; joints 2 (shoulder) and 3 (elbow) turn about the
local -y axis, so a positive angle *raises* the link. In the zero pose the arm points along +x.

The dynamics use the recursive Newton-Euler algorithm (RNEA):

    tau = M(q) qdd + C(q, qd) qd + g(q)

``M`` is built column by column from RNEA with unit accelerations, and ``C`` from the Christoffel
symbols of ``M``, so that ``Mdot - 2C`` is skew-symmetric (the property the adaptive controller's
Lyapunov proof needs). The same :class:`ArmParameters` generate the PyBullet URDF, so the model and
the simulator describe the same robot unless a parameter is perturbed on purpose.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np

GRAVITY = 9.81
N_JOINTS = 3
POINT_MASS_INERTIA = 1e-5  # kg m^2; the payload is (almost) a point mass at the tool point
_FD_STEP = 1e-6


@dataclass(frozen=True)
class Link:
    """One rigid link. ``com`` and ``inertia`` (about the COM) are in the link's joint frame."""

    mass: float
    com: tuple[float, float, float]
    inertia: tuple[float, float, float]  # principal moments (Ixx, Iyy, Izz)
    radius: float  # for the visual/collision cylinder only

    def __post_init__(self) -> None:
        if self.mass <= 0 or min(self.inertia) <= 0:
            raise ValueError("link mass and inertia must be positive")


def _rod_along_x(mass: float, length: float, radius: float) -> Link:
    axial = mass * radius**2 / 2
    transverse = mass * (3 * radius**2 + length**2) / 12
    return Link(mass, (length / 2, 0.0, 0.0), (axial, transverse, transverse), radius)


def _column_along_z(mass: float, length: float, radius: float) -> Link:
    axial = mass * radius**2 / 2
    transverse = mass * (3 * radius**2 + length**2) / 12
    return Link(mass, (0.0, 0.0, length / 2), (transverse, transverse, axial), radius)


@dataclass(frozen=True)
class ArmParameters:
    base_height: float = 0.10  # joint 1 above the floor
    d1: float = 0.30  # column: joint 1 -> joint 2 (along z)
    a2: float = 0.40  # upper arm: joint 2 -> joint 3 (along x)
    a3: float = 0.35  # forearm: joint 3 -> tool point (along x)
    m1: float = 3.0
    m2: float = 2.0
    m3: float = 1.5
    payload: float = 0.2  # kg at the tool point (gripper/tool); changed to model a picked-up object
    torque_limit: tuple[float, float, float] = (60.0, 120.0, 60.0)  # N m

    def __post_init__(self) -> None:
        lengths = (self.base_height, self.d1, self.a2, self.a3)
        if min(lengths) <= 0 or min(self.m1, self.m2, self.m3) <= 0 or self.payload < 0:
            raise ValueError("lengths and link masses must be positive and the payload non-negative")
        if len(self.torque_limit) != N_JOINTS or min(self.torque_limit) <= 0:
            raise ValueError("torque_limit needs three positive values")

    @property
    def links(self) -> tuple[Link, Link, Link]:
        return (
            _column_along_z(self.m1, self.d1, 0.05),
            _rod_along_x(self.m2, self.a2, 0.035),
            _rod_along_x(self.m3, self.a3, 0.03),
        )

    def with_payload(self, payload: float) -> ArmParameters:
        return replace(self, payload=payload)

    def scaled_masses(self, factor: float) -> ArmParameters:
        """The same arm with every link mass (and inertia) scaled - a model-error experiment."""
        return replace(self, m1=self.m1 * factor, m2=self.m2 * factor, m3=self.m3 * factor)


# --- rotations -------------------------------------------------------------------------------

AXES = (np.array([0.0, 0.0, 1.0]), np.array([0.0, -1.0, 0.0]), np.array([0.0, -1.0, 0.0]))


def _cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """3-vector cross product. ``np.cross`` is general-purpose and ~30x slower on single 3-vectors,
    which made it 90% of the controller run time."""
    return np.array([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])


def _rotation(axis: np.ndarray, angle: float) -> np.ndarray:
    """Rodrigues' formula."""
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(angle) * k + (1 - math.cos(angle)) * (k @ k)


def _joint_offsets(params: ArmParameters) -> tuple[np.ndarray, ...]:
    """Position of joint i+1 in frame i (frame 0 = world); the last entry is the tool point."""
    return (
        np.array([0.0, 0.0, params.base_height]),
        np.array([0.0, 0.0, params.d1]),
        np.array([params.a2, 0.0, 0.0]),
        np.array([params.a3, 0.0, 0.0]),
    )


@dataclass(frozen=True)
class _Body:
    mass: float
    com: np.ndarray
    inertia: np.ndarray  # 3x3 about the COM


def _bodies(params: ArmParameters) -> tuple[_Body, _Body, _Body]:
    """Link inertias; the payload is merged into link 3 with the parallel-axis theorem."""
    l1, l2, l3 = params.links
    b1 = _Body(l1.mass, np.array(l1.com), np.diag(l1.inertia))
    b2 = _Body(l2.mass, np.array(l2.com), np.diag(l2.inertia))
    tool = np.array([params.a3, 0.0, 0.0])
    m = l3.mass + params.payload
    com = (l3.mass * np.array(l3.com) + params.payload * tool) / m
    inertia = np.diag(l3.inertia) + params.payload * POINT_MASS_INERTIA * np.eye(3)
    for mass, c in ((l3.mass, np.array(l3.com)), (params.payload, tool)):
        d = c - com
        inertia = inertia + mass * (d @ d * np.eye(3) - np.outer(d, d))
    return b1, b2, _Body(m, com, inertia)


# --- dynamics --------------------------------------------------------------------------------


class ArmModel:
    """Kinematics and dynamics of the arm for one set of (possibly wrong) parameters."""

    def __init__(self, params: ArmParameters | None = None) -> None:
        self.params = params or ArmParameters()
        self._offsets = _joint_offsets(self.params)
        self._bodies = _bodies(self.params)

    def rnea(self, q, qd, qdd, gravity: float = GRAVITY) -> np.ndarray:
        """Joint torques for the given motion (recursive Newton-Euler, fixed base)."""
        q, qd, qdd = (np.asarray(v, dtype=float) for v in (q, qd, qdd))
        rot = [_rotation(AXES[i], q[i]) for i in range(N_JOINTS)]
        omega, alpha = np.zeros(3), np.zeros(3)
        accel = np.array([0.0, 0.0, gravity])  # base acceleration = -g: gravity for free
        forces, moments = [], []
        for i in range(N_JOINTS):
            r_t, p, z = rot[i].T, self._offsets[i], AXES[i]
            accel = r_t @ (accel + _cross(alpha, p) + _cross(omega, _cross(omega, p)))
            omega_parent = r_t @ omega
            omega = omega_parent + z * qd[i]
            alpha = r_t @ alpha + _cross(omega_parent, z * qd[i]) + z * qdd[i]
            body = self._bodies[i]
            accel_com = accel + _cross(alpha, body.com) + _cross(omega, _cross(omega, body.com))
            forces.append(body.mass * accel_com)
            moments.append(body.inertia @ alpha + _cross(omega, body.inertia @ omega))
        tau = np.zeros(N_JOINTS)
        f_child, n_child = np.zeros(3), np.zeros(3)
        for i in reversed(range(N_JOINTS)):
            if i + 1 < N_JOINTS:
                f_child, n_child = rot[i + 1] @ f_child, rot[i + 1] @ n_child
            n = (
                moments[i]
                + n_child
                + _cross(self._bodies[i].com, forces[i])
                + _cross(self._offsets[i + 1], f_child)
            )
            f = forces[i] + f_child
            tau[i] = n @ AXES[i]
            f_child, n_child = f, n
        return tau

    def mass_times(self, q, v) -> np.ndarray:
        """M(q) v with one RNEA call (zero velocity, zero gravity, acceleration v)."""
        return self.rnea(q, np.zeros(N_JOINTS), v, gravity=0.0)

    def mass_matrix(self, q) -> np.ndarray:
        zero = np.zeros(N_JOINTS)
        return np.column_stack([self.rnea(q, zero, e, gravity=0.0) for e in np.eye(N_JOINTS)])

    def gravity(self, q) -> np.ndarray:
        zero = np.zeros(N_JOINTS)
        return self.rnea(q, zero, zero)

    def bias(self, q, qd) -> np.ndarray:
        """C(q, qd) qd + g(q)."""
        return self.rnea(q, qd, np.zeros(N_JOINTS))

    def mass_matrix_derivatives(self, q) -> np.ndarray:
        """dM/dq_k stacked on axis 0 (central differences)."""
        q = np.asarray(q, dtype=float)
        out = np.empty((N_JOINTS, N_JOINTS, N_JOINTS))
        for k in range(N_JOINTS):
            step = np.zeros(N_JOINTS)
            step[k] = _FD_STEP
            out[k] = (self.mass_matrix(q + step) - self.mass_matrix(q - step)) / (2 * _FD_STEP)
        return out

    def coriolis_matrix(self, q, qd) -> np.ndarray:
        """C(q, qd) from the Christoffel symbols, so that Mdot - 2C is skew-symmetric."""
        dm = self.mass_matrix_derivatives(q)
        qd = np.asarray(qd, dtype=float)
        # c_kj = sum_i 1/2 (dM_kj/dq_i + dM_ki/dq_j - dM_ij/dq_k) qd_i
        christoffel = 0.5 * (dm.transpose(1, 2, 0) + dm.transpose(1, 0, 2) - dm)
        return np.einsum("kji,i->kj", christoffel, qd)

    def coriolis_times(self, q, qd, v) -> np.ndarray:
        """C(q, qd) v for the Christoffel C, without building dM/dq (10 RNEA calls instead of 18).

        (C v)_k = 1/2 [ (Mdot v)_k + ((dM/dq . v) qd)_k - d/dq_k (qd^T M v) ], where the first two terms
        are directional derivatives of M(q) v and M(q) qd, and the last is a gradient of a scalar.
        """
        q, qd, v = (np.asarray(x, dtype=float) for x in (q, qd, v))

        def directional(direction: np.ndarray, operand: np.ndarray) -> np.ndarray:
            step = _FD_STEP * direction
            return (self.mass_times(q + step, operand) - self.mass_times(q - step, operand)) / (2 * _FD_STEP)

        gradient = np.empty(N_JOINTS)
        for k in range(N_JOINTS):
            step = np.zeros(N_JOINTS)
            step[k] = _FD_STEP
            gradient[k] = qd @ (self.mass_times(q + step, v) - self.mass_times(q - step, v)) / (2 * _FD_STEP)
        return 0.5 * (directional(qd, v) + directional(v, qd) - gradient)

    def forward_dynamics(self, q, qd, tau) -> np.ndarray:
        return np.linalg.solve(self.mass_matrix(q), np.asarray(tau, dtype=float) - self.bias(q, qd))

    def energy(self, q, qd) -> float:
        """Kinetic + potential energy (potential measured from the floor)."""
        qd = np.asarray(qd, dtype=float)
        kinetic = 0.5 * qd @ self.mass_matrix(q) @ qd
        potential = 0.0
        transform_r, transform_p = np.eye(3), np.zeros(3)
        for i in range(N_JOINTS):
            transform_p = transform_p + transform_r @ self._offsets[i]
            transform_r = transform_r @ _rotation(AXES[i], q[i])
            body = self._bodies[i]
            potential += body.mass * GRAVITY * (transform_p + transform_r @ body.com)[2]
        return float(kinetic + potential)

    # --- kinematics ----------------------------------------------------------------------------

    def forward_kinematics(self, q) -> np.ndarray:
        """Tool-point position in the world frame."""
        q1, q2, q3 = q
        r = self.params.a2 * math.cos(q2) + self.params.a3 * math.cos(q2 + q3)
        z = self.params.a2 * math.sin(q2) + self.params.a3 * math.sin(q2 + q3)
        return np.array([r * math.cos(q1), r * math.sin(q1), self.shoulder_height + z])

    @property
    def shoulder_height(self) -> float:
        return self.params.base_height + self.params.d1

    def jacobian(self, q) -> np.ndarray:
        """Linear-velocity Jacobian of the tool point."""
        q1, q2, q3 = q
        a2, a3 = self.params.a2, self.params.a3
        r = a2 * math.cos(q2) + a3 * math.cos(q2 + q3)
        z = a2 * math.sin(q2) + a3 * math.sin(q2 + q3)
        c1, s1 = math.cos(q1), math.sin(q1)
        dr = (-z, -a3 * math.sin(q2 + q3))
        dz = (r, a3 * math.cos(q2 + q3))
        return np.array(
            [
                [-r * s1, c1 * dr[0], c1 * dr[1]],
                [r * c1, s1 * dr[0], s1 * dr[1]],
                [0.0, dz[0], dz[1]],
            ]
        )

    def jacobian_dot_times(self, q, qd, v) -> np.ndarray:
        """Jdot(q, qd) @ v, with Jdot = sum_k dJ/dq_k qd_k (central difference along qd)."""
        q, qd = np.asarray(q, dtype=float), np.asarray(qd, dtype=float)
        j_dot = (self.jacobian(q + _FD_STEP * qd) - self.jacobian(q - _FD_STEP * qd)) / (2 * _FD_STEP)
        return j_dot @ np.asarray(v, dtype=float)

    def inverse_kinematics(self, position, elbow_up: bool = True) -> np.ndarray:
        """Analytical IK. Raises ValueError when the point is out of reach."""
        x, y, z = position
        a2, a3 = self.params.a2, self.params.a3
        r = math.hypot(x, y)
        if r < 1e-9:
            raise ValueError("the point is on the base axis: joint 1 is undefined there")
        h = z - self.shoulder_height
        cos_q3 = (r * r + h * h - a2 * a2 - a3 * a3) / (2 * a2 * a3)
        if abs(cos_q3) > 1.0:
            raise ValueError(f"point {tuple(position)} is out of reach")
        q3 = -math.acos(cos_q3) if elbow_up else math.acos(cos_q3)
        q2 = math.atan2(h, r) - math.atan2(a3 * math.sin(q3), a2 + a3 * math.cos(q3))
        return np.array([math.atan2(y, x), q2, q3])

    # --- payload regressor (used by the adaptive controller) -----------------------------------

    def payload_regressor(self, q, qd, qd_ref, qdd_ref) -> np.ndarray:
        """Y with tau_payload = Y * m for a point mass m at the tool point.

        M_p = m J^T J and C_p = m J^T Jdot (so Mdot_p - 2 C_p is skew), hence
        Y = J^T (J qdd_ref + Jdot qd_ref + [0, 0, g]).
        """
        j = self.jacobian(q)
        lift = np.array([0.0, 0.0, GRAVITY])
        return j.T @ (j @ np.asarray(qdd_ref, dtype=float) + self.jacobian_dot_times(q, qd, qd_ref) + lift)


@dataclass(frozen=True)
class JointState:
    q: np.ndarray = field(default_factory=lambda: np.zeros(N_JOINTS))
    qd: np.ndarray = field(default_factory=lambda: np.zeros(N_JOINTS))
