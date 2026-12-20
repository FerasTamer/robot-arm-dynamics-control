"""Closed-loop runs: controller + PyBullet arm + reference trajectory, with logging and metrics."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np

from arm.controllers import Controller
from arm.model import ArmModel, ArmParameters
from arm.sim import ArmSim, SimConfig
from arm.trajectory import Reference, Trajectory


@dataclass(frozen=True)
class PayloadEvent:
    """At ``time`` the mass at the tool point becomes ``mass`` (the arm grasps or drops an object)."""

    time: float
    mass: float


@dataclass(frozen=True)
class RunConfig:
    robot: ArmParameters = field(default_factory=ArmParameters)  # the *true* robot
    time_step: float = 1e-3
    payload_events: tuple[PayloadEvent, ...] = ()
    gui: bool = False


@dataclass(frozen=True)
class StepInfo:
    sim: ArmSim
    t: float
    q: np.ndarray
    ref: Reference
    tau: np.ndarray
    payload: float
    payload_estimate: float | None


@dataclass
class Metrics:
    rms_joint_error_deg: float
    max_joint_error_deg: float
    rms_tool_error_mm: float
    max_tool_error_mm: float
    rms_torque: tuple[float, float, float]
    saturated_fraction: float
    final_payload_estimate: float | None


@dataclass
class RunResult:
    controller: str
    time: np.ndarray
    q: np.ndarray
    q_ref: np.ndarray
    tau: np.ndarray
    tool: np.ndarray
    tool_ref: np.ndarray
    payload: np.ndarray
    payload_estimate: np.ndarray
    metrics: Metrics


def _rms(x: np.ndarray) -> float:
    return math.sqrt(float(np.mean(np.square(x))))


def run(
    controller: Controller,
    trajectory: Trajectory,
    config: RunConfig | None = None,
    on_step: Callable[[StepInfo], None] | None = None,
) -> RunResult:
    """Track ``trajectory`` from rest at its start; one control update per physics step."""
    config = config or RunConfig()
    events: Sequence[PayloadEvent] = sorted(config.payload_events, key=lambda e: e.time)
    truth = ArmModel(config.robot)  # only for logging the tool point, never fed to the controller
    controller.reset()
    log: dict[str, list] = {k: [] for k in ("t", "q", "q_ref", "tau", "payload", "est")}
    payload = config.robot.payload
    next_event = 0
    with ArmSim(SimConfig(config.robot, config.time_step, config.gui), q0=trajectory(0.0).q) as sim:
        steps = round(trajectory.duration / config.time_step)
        for k in range(steps):
            t = k * config.time_step
            while next_event < len(events) and events[next_event].time <= t:
                payload = events[next_event].mass
                sim.set_payload(payload)
                next_event += 1
            q, qd = sim.state()
            ref = trajectory(t)
            tau = sim.step(controller.command(t, q, qd, ref, config.time_step))
            for key, value in zip(
                ("t", "q", "q_ref", "tau", "payload", "est"),
                (t, q, ref.q, tau, payload, controller.payload_estimate),
                strict=True,
            ):
                log[key].append(value)
            if on_step is not None:
                on_step(StepInfo(sim, t, q, ref, tau, payload, controller.payload_estimate))
    q, q_ref = np.array(log["q"]), np.array(log["q_ref"])
    tool = np.array([truth.forward_kinematics(v) for v in q])
    tool_ref = np.array([truth.forward_kinematics(v) for v in q_ref])
    tau = np.array(log["tau"])
    estimate = np.array([np.nan if v is None else v for v in log["est"]])
    return RunResult(
        controller.name,
        np.array(log["t"]),
        q,
        q_ref,
        tau,
        tool,
        tool_ref,
        np.array(log["payload"]),
        estimate,
        _metrics(q, q_ref, tool, tool_ref, tau, config.robot, estimate),
    )


def _metrics(q, q_ref, tool, tool_ref, tau, robot: ArmParameters, estimate) -> Metrics:
    joint_error = np.degrees(np.linalg.norm(q - q_ref, axis=1))
    tool_error = 1000 * np.linalg.norm(tool - tool_ref, axis=1)
    limit = np.asarray(robot.torque_limit)
    saturated = np.any(np.isclose(np.abs(tau), limit), axis=1)
    return Metrics(
        rms_joint_error_deg=_rms(joint_error),
        max_joint_error_deg=float(joint_error.max()),
        rms_tool_error_mm=_rms(tool_error),
        max_tool_error_mm=float(tool_error.max()),
        rms_torque=tuple(_rms(tau[:, j]) for j in range(3)),
        saturated_fraction=float(saturated.mean()),
        final_payload_estimate=None if np.isnan(estimate[-1]) else float(estimate[-1]),
    )
