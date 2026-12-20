"""Watch the arm in PyBullet: it tracks a 15 cm circle and grasps an unknown 1.7 kg payload at t = 2 s.

    python demo.py                        # adaptive (Slotine-Li) controller
    python demo.py --controller ctc       # computed torque with the old 0.2 kg model: it sags
    python demo.py --speed 0.5            # slow motion

Grey line: reference circle. Coloured trail: where the tool point actually went (red while the error
is above 5 mm). The payload block turns red when it is grasped.
"""

from __future__ import annotations

import argparse
import logging
import time

import numpy as np
import pybullet as p

from arm.controllers import AdaptiveComputedTorque, ComputedTorque
from arm.model import ArmModel, ArmParameters
from arm.run import PayloadEvent, RunConfig, StepInfo, run
from arm.trajectory import CartesianCircle

LOG = logging.getLogger("demo")
ROBOT = ArmParameters()
GRASP = PayloadEvent(time=2.0, mass=1.7)
DRAW_EVERY = 20  # physics steps between trail segments / overlay updates
ERROR_ALARM_MM = 5.0
TRAIL_OK, TRAIL_BAD, REFERENCE = (0.15, 0.49, 0.88), (0.93, 0.27, 0.28), (0.6, 0.6, 0.6)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--controller", choices=("adaptive", "ctc"), default="adaptive")
    parser.add_argument("--speed", type=float, default=1.0, help="playback speed (x real time)")
    parser.add_argument("--laps", type=float, default=4.0)
    args = parser.parse_args()
    if args.speed <= 0 or args.laps <= 0:
        parser.error("--speed and --laps must be positive")
    return args


class Overlay:
    """Draws the reference, the tool trail and a status line; paces playback to wall-clock time."""

    def __init__(self, trajectory: CartesianCircle, model: ArmModel, speed: float, label: str) -> None:
        self.trajectory, self.model, self.speed, self.label = trajectory, model, speed, label
        self.started: float | None = None
        self.last_tip: np.ndarray | None = None
        self.text_id = -1

    def _setup(self, client: int) -> None:
        p.resetDebugVisualizerCamera(1.2, 60, -20, [0.35, 0.0, 0.4], physicsClientId=client)
        ts = np.linspace(0.0, self.trajectory.duration, 400)
        points = [self.trajectory.position(t) for t in ts]
        for a, b in zip(points[:-1], points[1:], strict=True):
            p.addUserDebugLine(a, b, REFERENCE, 1.0, physicsClientId=client)
        self.started = time.perf_counter()

    def __call__(self, info: StepInfo) -> None:
        client = info.sim.client
        if self.started is None:
            self._setup(client)
        if round(info.t / info.sim.config.time_step) % DRAW_EVERY:
            return
        tip = self.model.forward_kinematics(info.q)
        error_mm = 1000 * float(np.linalg.norm(tip - self.model.forward_kinematics(info.ref.q)))
        if self.last_tip is not None:
            colour = TRAIL_BAD if error_mm > ERROR_ALARM_MM else TRAIL_OK
            p.addUserDebugLine(self.last_tip, tip, colour, 3.0, physicsClientId=client)
        self.last_tip = tip
        estimate = "" if info.payload_estimate is None else f"   estimate {info.payload_estimate:.2f} kg"
        status = (
            f"{self.label}   t {info.t:4.1f} s   payload {info.payload:.1f} kg{estimate}"
            f"   error {error_mm:5.1f} mm"
        )
        self.text_id = p.addUserDebugText(
            status,
            [0.0, -0.45, 0.95],
            [0.1, 0.1, 0.1],
            1.2,
            replaceItemUniqueId=self.text_id,
            physicsClientId=client,
        )
        delay = info.t / self.speed - (time.perf_counter() - self.started)
        if delay > 0:
            time.sleep(delay)


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    nominal = ArmModel(ROBOT)
    if args.controller == "adaptive":
        controller = AdaptiveComputedTorque(ArmModel(ROBOT.with_payload(0.0)), initial_payload=ROBOT.payload)
    else:
        controller = ComputedTorque(nominal)
    trajectory = CartesianCircle(nominal, laps=args.laps)
    overlay = Overlay(trajectory, nominal, args.speed, controller.name)
    result = run(controller, trajectory, RunConfig(payload_events=(GRASP,), gui=True), on_step=overlay)
    m = result.metrics
    LOG.info(
        "%s: RMS tool error %.2f mm, max %.2f mm, final payload estimate %s",
        controller.name,
        m.rms_tool_error_mm,
        m.max_tool_error_mm,
        m.final_payload_estimate,
    )


if __name__ == "__main__":
    main()
