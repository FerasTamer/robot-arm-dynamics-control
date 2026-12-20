"""Closed-loop runs in PyBullet (short, so the suite stays fast)."""

import numpy as np
import pytest

from arm.controllers import PD, AdaptiveComputedTorque, ComputedTorque
from arm.model import ArmModel, ArmParameters
from arm.run import PayloadEvent, RunConfig, run
from arm.trajectory import CartesianCircle, QuinticSweep

PARAMS = ArmParameters()
SHORT_SWEEP = QuinticSweep([(0.0, 0.3, -0.8), (0.8, 0.8, -1.4)], 1.0)


def test_computed_torque_tracks_far_better_than_pd():
    ctc = run(ComputedTorque(ArmModel(PARAMS)), SHORT_SWEEP)
    pd = run(PD(kp=200.0, kd=20.0), SHORT_SWEEP)
    assert ctc.metrics.rms_tool_error_mm < 1.0
    assert pd.metrics.rms_tool_error_mm > 10 * ctc.metrics.rms_tool_error_mm
    assert len(ctc.time) == 1000
    assert ctc.q.shape == ctc.q_ref.shape == ctc.tool.shape == (1000, 3)


def test_torques_are_saturated_at_the_limits():
    violent = QuinticSweep([(0.0, 0.3, -0.8), (0.8, 0.8, -1.4)], 0.1)  # ~460 rad/s^2 peak
    result = run(PD(kp=1e5, kd=500.0), violent)
    assert np.all(np.abs(result.tau) <= np.asarray(PARAMS.torque_limit) + 1e-9)
    assert result.metrics.saturated_fraction > 0


def test_payload_event_is_applied_at_its_time():
    config = RunConfig(payload_events=(PayloadEvent(time=0.5, mass=1.0),))
    result = run(ComputedTorque(ArmModel(PARAMS)), SHORT_SWEEP, config)
    assert np.all(result.payload[result.time < 0.5] == PARAMS.payload)
    assert np.all(result.payload[result.time >= 0.5] == 1.0)
    assert np.isnan(result.payload_estimate).all()


def test_adaptive_controller_learns_an_unknown_payload():
    trajectory = CartesianCircle(ArmModel(PARAMS), laps=1.5)
    config = RunConfig(payload_events=(PayloadEvent(time=0.5, mass=1.2),))
    result = run(AdaptiveComputedTorque(ArmModel(PARAMS.with_payload(0.0)), 0.2), trajectory, config)
    assert result.metrics.final_payload_estimate == pytest.approx(1.2, rel=0.05)
