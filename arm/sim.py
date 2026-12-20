"""PyBullet simulation of the arm in pure torque control.

The URDF is generated from :class:`ArmParameters`, so the simulated robot is exactly the robot the
model describes. Three things matter for that match and are set explicitly:

* ``URDF_USE_INERTIA_FROM_FILE`` - otherwise Bullet recomputes inertia from the collision shapes;
* the default velocity motors are disabled (``VELOCITY_CONTROL`` with zero force) - otherwise every
  joint is held by a hidden motor and torque commands are partly cancelled;
* link damping is set to zero - Bullet adds 0.04 linear/angular damping by default.
"""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pybullet as p

from arm.model import N_JOINTS, POINT_MASS_INERTIA, ArmParameters, Link

MIN_URDF_MASS = 1e-4  # Bullet needs a positive mass on every moving link
PAYLOAD_RGBA_EMPTY = (0.25, 0.25, 0.25, 1.0)
PAYLOAD_RGBA_LOADED = (0.85, 0.2, 0.15, 1.0)


def _inertial(link: Link) -> str:
    ixx, iyy, izz = link.inertia
    return (
        f'<inertial><origin xyz="{link.com[0]} {link.com[1]} {link.com[2]}"/><mass value="{link.mass}"/>'
        f'<inertia ixx="{ixx}" iyy="{iyy}" izz="{izz}" ixy="0" ixz="0" iyz="0"/></inertial>'
    )


def _cylinder(length: float, radius: float, along_x: bool, rgba: str) -> str:
    origin = (
        f'<origin xyz="{length / 2} 0 0" rpy="0 1.5707963 0"/>'
        if along_x
        else (f'<origin xyz="0 0 {length / 2}"/>')
    )
    geometry = f'<geometry><cylinder length="{length}" radius="{radius}"/></geometry>'
    return (
        f'<visual>{origin}{geometry}<material name="m{rgba}"><color rgba="{rgba}"/></material></visual>'
        f"<collision>{origin}{geometry}</collision>"
    )


def arm_urdf(params: ArmParameters) -> str:
    l1, l2, l3 = params.links
    payload = max(params.payload, MIN_URDF_MASS)
    point = POINT_MASS_INERTIA * payload
    base_visual = _cylinder(params.base_height, 0.09, False, "0.3 0.3 0.32 1")
    return f"""<?xml version="1.0"?>
<robot name="rrr_arm">
  <link name="base"><inertial><mass value="5.0"/>
    <inertia ixx="0.02" iyy="0.02" izz="0.02" ixy="0" ixz="0" iyz="0"/></inertial>{base_visual}</link>
  <link name="column">{_inertial(l1)}{_cylinder(params.d1, l1.radius, False, "0.15 0.42 0.85 1")}</link>
  <link name="upper_arm">{_inertial(l2)}{_cylinder(params.a2, l2.radius, True, "0.95 0.6 0.1 1")}</link>
  <link name="forearm">{_inertial(l3)}{_cylinder(params.a3, l3.radius, True, "0.15 0.42 0.85 1")}</link>
  <link name="payload">
    <inertial><mass value="{payload}"/>
      <inertia ixx="{point}" iyy="{point}" izz="{point}" ixy="0" ixz="0" iyz="0"/></inertial>
    <visual><geometry><box size="0.06 0.06 0.06"/></geometry>
      <material name="payload"><color rgba="0.25 0.25 0.25 1"/></material></visual>
  </link>
  <joint name="yaw" type="revolute"><parent link="base"/><child link="column"/>
    <origin xyz="0 0 {params.base_height}"/><axis xyz="0 0 1"/>
    <limit lower="-3.14" upper="3.14" effort="{params.torque_limit[0]}" velocity="20"/></joint>
  <joint name="shoulder" type="revolute"><parent link="column"/><child link="upper_arm"/>
    <origin xyz="0 0 {params.d1}"/><axis xyz="0 -1 0"/>
    <limit lower="-3.14" upper="3.14" effort="{params.torque_limit[1]}" velocity="20"/></joint>
  <joint name="elbow" type="revolute"><parent link="upper_arm"/><child link="forearm"/>
    <origin xyz="{params.a2} 0 0"/><axis xyz="0 -1 0"/>
    <limit lower="-3.14" upper="3.14" effort="{params.torque_limit[2]}" velocity="20"/></joint>
  <joint name="tool" type="fixed"><parent link="forearm"/><child link="payload"/>
    <origin xyz="{params.a3} 0 0"/></joint>
</robot>
"""


@dataclass
class SimConfig:
    params: ArmParameters
    time_step: float = 1e-3
    gui: bool = False

    def __post_init__(self) -> None:
        if not 0 < self.time_step <= 0.01:
            raise ValueError("time_step must be in (0, 0.01] s")


class ArmSim:
    """Owns one PyBullet client. Use as a context manager or call :meth:`close`."""

    def __init__(self, config: SimConfig, q0=None) -> None:
        self.config = config
        self.params = config.params
        self.client = p.connect(p.GUI if config.gui else p.DIRECT)
        self.lost_connection = False
        p.setGravity(0, 0, -9.81, physicsClientId=self.client)
        p.setTimeStep(config.time_step, physicsClientId=self.client)
        self.time = 0.0
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "arm.urdf"
            path.write_text(arm_urdf(self.params), encoding="utf-8")
            self.robot = p.loadURDF(
                str(path),
                useFixedBase=True,
                flags=p.URDF_USE_INERTIA_FROM_FILE,
                physicsClientId=self.client,
            )
        self.joints = list(range(N_JOINTS))
        self.payload_link = N_JOINTS
        for link in range(-1, N_JOINTS + 1):
            p.changeDynamics(
                self.robot,
                link,
                linearDamping=0.0,
                angularDamping=0.0,
                jointDamping=0.0,
                physicsClientId=self.client,
            )
        p.setJointMotorControlArray(
            self.robot,
            self.joints,
            p.VELOCITY_CONTROL,
            forces=[0.0] * N_JOINTS,
            physicsClientId=self.client,
        )
        self.reset(np.zeros(N_JOINTS) if q0 is None else q0)

    def reset(self, q, qd=None) -> None:
        qd = np.zeros(N_JOINTS) if qd is None else qd
        for j in self.joints:
            p.resetJointState(self.robot, j, float(q[j]), float(qd[j]), physicsClientId=self.client)

    def state(self) -> tuple[np.ndarray, np.ndarray]:
        states = p.getJointStates(self.robot, self.joints, physicsClientId=self.client)
        return np.array([s[0] for s in states]), np.array([s[1] for s in states])

    def saturate(self, tau) -> np.ndarray:
        limit = np.asarray(self.params.torque_limit)
        return np.clip(np.asarray(tau, dtype=float), -limit, limit)

    def step(self, tau) -> np.ndarray:
        """Apply (saturated) joint torques for one time step; returns the torques applied."""
        applied = self.saturate(tau)
        p.setJointMotorControlArray(
            self.robot, self.joints, p.TORQUE_CONTROL, forces=applied.tolist(), physicsClientId=self.client
        )
        p.stepSimulation(physicsClientId=self.client)
        self.time += self.config.time_step
        return applied

    def set_payload(self, mass: float) -> None:
        """Change the mass at the tool point, e.g. the arm picks up an object."""
        if mass < 0:
            raise ValueError("payload mass must be non-negative")
        mass = max(mass, MIN_URDF_MASS)
        point = POINT_MASS_INERTIA * mass
        p.changeDynamics(
            self.robot,
            self.payload_link,
            mass=mass,
            localInertiaDiagonal=[point] * 3,
            physicsClientId=self.client,
        )
        colour = PAYLOAD_RGBA_LOADED if mass > self.params.payload + 1e-9 else PAYLOAD_RGBA_EMPTY
        p.changeVisualShape(self.robot, self.payload_link, rgbaColor=colour, physicsClientId=self.client)

    def tool_position(self) -> np.ndarray:
        state = p.getLinkState(
            self.robot, self.payload_link, computeForwardKinematics=True, physicsClientId=self.client
        )
        return np.array(state[4])  # link frame origin = tool point

    # --- reference values from Bullet's own dynamics, for validating the model ----------------

    def bullet_mass_matrix(self, q) -> np.ndarray:
        return np.array(p.calculateMassMatrix(self.robot, [float(v) for v in q], physicsClientId=self.client))

    def bullet_inverse_dynamics(self, q, qd, qdd) -> np.ndarray:
        return np.array(
            p.calculateInverseDynamics(
                self.robot,
                [float(v) for v in q],
                [float(v) for v in qd],
                [float(v) for v in qdd],
                physicsClientId=self.client,
            )
        )

    def close(self) -> None:
        if p.isConnected(self.client):
            p.disconnect(self.client)
        else:
            self.lost_connection = True

    def __enter__(self) -> ArmSim:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
