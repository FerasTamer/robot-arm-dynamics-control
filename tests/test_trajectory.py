import numpy as np
import pytest

from arm.model import ArmModel
from arm.trajectory import DEFAULT_SWEEP, CartesianCircle, QuinticSweep

MODEL = ArmModel()
H = 1e-5


def _check_derivatives(traj, times):
    for t in times:
        ref, before, after = traj(t), traj(t - H), traj(t + H)
        assert ref.qd == pytest.approx((after.q - before.q) / (2 * H), abs=1e-5)
        assert ref.qdd == pytest.approx((after.qd - before.qd) / (2 * H), abs=1e-4)


def test_sweep_passes_waypoints_at_rest():
    sweep = QuinticSweep(DEFAULT_SWEEP, 1.0)
    assert sweep.duration == pytest.approx(4.0)
    for k, waypoint in enumerate(DEFAULT_SWEEP):
        ref = sweep(float(k))
        assert ref.q == pytest.approx(waypoint)
        assert ref.qd == pytest.approx(np.zeros(3), abs=1e-12)


def test_sweep_derivatives_are_consistent():
    _check_derivatives(QuinticSweep(DEFAULT_SWEEP, 1.0), [0.2, 0.5, 1.7, 3.9])


def test_circle_starts_at_rest_and_stays_on_the_circle():
    circle = CartesianCircle(MODEL)
    assert circle(0.0).qd == pytest.approx(np.zeros(3), abs=1e-12)
    for t in np.linspace(0, circle.duration, 50):
        x = MODEL.forward_kinematics(circle(t).q)
        assert np.linalg.norm(x - circle.centre) == pytest.approx(circle.radius, abs=1e-9)
        assert x[0] == pytest.approx(circle.centre[0], abs=1e-9)


def test_circle_derivatives_are_consistent_across_the_ramp():
    _check_derivatives(CartesianCircle(MODEL), [0.3, 0.99, 1.01, 2.5, 5.0])


def test_circle_completes_the_requested_laps():
    circle = CartesianCircle(MODEL, laps=2.0)
    start, end = circle.position(0.0), circle.position(circle.duration)
    assert end == pytest.approx(start, abs=1e-9)


def test_unreachable_circle_is_rejected_up_front():
    with pytest.raises(ValueError, match="out of reach"):
        CartesianCircle(MODEL, centre=(0.75, 0.0, 0.45), radius=0.2)  # reach is 0.75 m


def test_invalid_trajectory_settings_are_rejected():
    with pytest.raises(ValueError):
        QuinticSweep([(0, 0, 0)], 1.0)
    with pytest.raises(ValueError):
        CartesianCircle(MODEL, radius=-0.1)
