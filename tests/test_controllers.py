import numpy as np
import pytest

from arm.controllers import PD, AdaptiveComputedTorque, AdaptiveGains, ComputedTorque, PDGravity
from arm.model import ArmModel, ArmParameters
from arm.trajectory import Reference

PARAMS = ArmParameters()
MODEL = ArmModel(PARAMS)
BARE = ArmModel(PARAMS.with_payload(0.0))
DT = 1e-3
Q = np.array([0.3, 0.8, -1.2])
QD = np.array([0.5, -0.4, 0.9])
QDD = np.array([1.0, -2.0, 0.5])
ON_REF = Reference(Q, QD, QDD)


def test_pd_is_proportional_plus_derivative():
    ctrl = PD(kp=[10, 20, 30], kd=[1, 2, 3])
    ref = Reference(Q + 0.1, QD + 1.0, QDD)
    np.testing.assert_allclose(ctrl.command(0, Q, QD, ref, DT), [1 + 1, 2 + 2, 3 + 3])


def test_negative_gains_are_rejected():
    with pytest.raises(ValueError):
        PD(kp=-1.0, kd=1.0)


def test_pd_gravity_holds_the_arm_at_rest():
    ctrl = PDGravity(MODEL, kp=100.0, kd=10.0)
    at_rest = Reference(Q, np.zeros(3), np.zeros(3))
    np.testing.assert_allclose(ctrl.command(0, Q, np.zeros(3), at_rest, DT), MODEL.gravity(Q))


def test_computed_torque_on_reference_is_the_inverse_dynamics():
    ctrl = ComputedTorque(MODEL)
    np.testing.assert_allclose(ctrl.command(0, Q, QD, ON_REF, DT), MODEL.rnea(Q, QD, QDD), atol=1e-9)


def test_computed_torque_rejects_bad_tuning():
    with pytest.raises(ValueError):
        ComputedTorque(MODEL, natural_frequency=0.0)


def test_adaptive_with_the_true_payload_on_reference_is_the_inverse_dynamics():
    ctrl = AdaptiveComputedTorque(BARE, initial_payload=PARAMS.payload)
    tau = ctrl.command(0, Q, QD, ON_REF, DT)
    # The regressor treats the payload as an ideal point mass; the model gives it a tiny rotational
    # inertia (POINT_MASS_INERTIA * m = 2e-6 kg m^2), worth ~3e-6 N m at this acceleration.
    np.testing.assert_allclose(tau, MODEL.rnea(Q, QD, QDD), atol=1e-5)
    assert ctrl.payload_estimate == pytest.approx(PARAMS.payload)  # s = 0: no adaptation


def test_adaptive_estimate_moves_against_the_sliding_variable_and_resets():
    ctrl = AdaptiveComputedTorque(BARE, initial_payload=0.5)
    lagging = Reference(Q + 0.01, QD, QDD)  # arm below/behind the reference
    for _ in range(50):
        ctrl.command(0, Q, QD, lagging, DT)
    assert ctrl.payload_estimate != pytest.approx(0.5)
    ctrl.reset()
    assert ctrl.payload_estimate == 0.5


def test_adaptive_estimate_is_projected_onto_its_bounds():
    gains = AdaptiveGains(gamma=1e6, max_payload=2.0)
    ctrl = AdaptiveComputedTorque(BARE, initial_payload=1.0, gains=gains)
    for offset in (0.5, -0.5):
        ctrl.command(0, Q, QD, Reference(Q + offset, QD, QDD), DT)
        assert 0.0 <= ctrl.payload_estimate <= 2.0


def test_adaptive_requires_a_model_without_payload():
    with pytest.raises(ValueError):
        AdaptiveComputedTorque(MODEL, initial_payload=0.2)


def test_adaptive_gains_must_be_positive():
    with pytest.raises(ValueError):
        AdaptiveGains(gamma=0.0)
