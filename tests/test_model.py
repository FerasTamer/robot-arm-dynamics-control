import numpy as np
import pytest

from arm.model import ArmModel, ArmParameters
from arm.sim import ArmSim, SimConfig

PARAMS = ArmParameters()
RNG = np.random.default_rng(0)
STATES = [(RNG.uniform(-2, 2, 3), RNG.uniform(-3, 3, 3), RNG.uniform(-10, 10, 3)) for _ in range(25)]


@pytest.fixture(scope="module")
def sim():
    with ArmSim(SimConfig(PARAMS)) as s:
        yield s


@pytest.fixture(scope="module")
def model():
    return ArmModel(PARAMS)


def test_mass_matrix_matches_bullet(model, sim):
    for q, _, _ in STATES:
        assert model.mass_matrix(q) == pytest.approx(sim.bullet_mass_matrix(q), abs=1e-9)


def test_inverse_dynamics_matches_bullet(model, sim):
    for q, qd, qdd in STATES:
        assert model.rnea(q, qd, qdd) == pytest.approx(sim.bullet_inverse_dynamics(q, qd, qdd), abs=1e-8)


def test_model_with_other_payload_matches_bullet_after_change_dynamics():
    heavy = PARAMS.with_payload(1.7)
    with ArmSim(SimConfig(PARAMS)) as s:
        s.set_payload(1.7)
        for q, qd, qdd in STATES[:5]:
            expected = s.bullet_inverse_dynamics(q, qd, qdd)
            assert ArmModel(heavy).rnea(q, qd, qdd) == pytest.approx(expected, abs=1e-8)


def test_mass_matrix_is_symmetric_positive_definite(model):
    for q, _, _ in STATES:
        m = model.mass_matrix(q)
        assert m == pytest.approx(m.T, abs=1e-12)
        assert np.linalg.eigvalsh(m).min() > 0


def test_coriolis_matrix_reproduces_bias_and_skew_property(model):
    for q, qd, _ in STATES:
        c = model.coriolis_matrix(q, qd)
        assert c @ qd + model.gravity(q) == pytest.approx(model.bias(q, qd), abs=1e-6)
        m_dot = np.einsum("kij,k->ij", model.mass_matrix_derivatives(q), qd)
        skew = m_dot - 2 * c
        assert skew == pytest.approx(-skew.T, abs=1e-6)


def test_forward_dynamics_inverts_rnea(model):
    for q, qd, qdd in STATES:
        assert model.forward_dynamics(q, qd, model.rnea(q, qd, qdd)) == pytest.approx(qdd, abs=1e-9)


def test_energy_is_conserved_in_free_motion(sim, model):
    # A double-pendulum swing in a vertical plane. (With yaw velocity the hanging arm spins up to
    # tens of rad/s by conservation of angular momentum - physically right, but a stiff test case.)
    q0, qd0 = np.array([0.3, -1.0, -0.4]), np.array([0.0, 1.0, -1.0])  # stays clear of joint limits
    sim.reset(q0, qd0)
    start = model.energy(q0, qd0)
    for _ in range(2000):  # 2 s of free swinging, zero torque
        sim.step(np.zeros(3))
        q, qd = sim.state()
        assert model.energy(q, qd) == pytest.approx(start, rel=1e-3)
        assert np.all(np.abs(q) < 3.0)


def test_forward_kinematics_matches_bullet_tool_point(model, sim):
    for q, _, _ in STATES[:10]:
        sim.reset(q)
        # Bullet stores link poses in single precision internally: agree to about 1e-8 m.
        assert model.forward_kinematics(q) == pytest.approx(sim.tool_position(), abs=1e-7)


def test_jacobian_matches_finite_differences(model):
    q = np.array([0.4, 0.7, -1.1])
    eps = 1e-6
    numeric = np.column_stack(
        [
            (model.forward_kinematics(q + e * eps) - model.forward_kinematics(q - e * eps)) / (2 * eps)
            for e in np.eye(3)
        ]
    )
    assert model.jacobian(q) == pytest.approx(numeric, abs=1e-8)


@pytest.mark.parametrize("elbow_up", [True, False])
def test_inverse_kinematics_round_trip(model, elbow_up):
    for target in ([0.45, 0.1, 0.5], [-0.2, 0.4, 0.2], [0.3, -0.3, 0.7]):
        q = model.inverse_kinematics(target, elbow_up=elbow_up)
        assert model.forward_kinematics(q) == pytest.approx(target, abs=1e-12)
        assert (q[2] < 0) == elbow_up


def test_inverse_kinematics_rejects_unreachable_points(model):
    with pytest.raises(ValueError, match="out of reach"):
        model.inverse_kinematics([2.0, 0.0, 0.4])
    with pytest.raises(ValueError, match="base axis"):
        model.inverse_kinematics([0.0, 0.0, 0.5])


def test_payload_regressor_is_the_payload_contribution(model):
    heavy = ArmModel(PARAMS.with_payload(PARAMS.payload + 1.5))
    for q, qd, qdd in STATES[:10]:
        expected = heavy.rnea(q, qd, qdd) - model.rnea(q, qd, qdd)
        # The regressor treats the payload as an ideal point mass; the model gives it a tiny
        # rotational inertia (1e-5 m^2 x mass), which accounts for the ~1e-4 N m difference.
        assert model.payload_regressor(q, qd, qd, qdd) * 1.5 == pytest.approx(expected, abs=5e-4)


def test_invalid_parameters_are_rejected():
    with pytest.raises(ValueError):
        ArmParameters(a2=0.0)
    with pytest.raises(ValueError):
        ArmParameters(payload=-1.0)
    with pytest.raises(ValueError):
        ArmParameters(torque_limit=(1.0, 2.0))


def test_coriolis_times_matches_the_christoffel_matrix(model):
    rng = np.random.default_rng(11)
    for _ in range(10):
        q, qd, v = rng.uniform(-1.5, 1.5, (3, 3))
        np.testing.assert_allclose(
            model.coriolis_times(q, qd, v), model.coriolis_matrix(q, qd) @ v, atol=1e-6
        )


def test_mass_times_is_the_mass_matrix_product(model):
    q, v = np.array([0.3, 0.8, -1.2]), np.array([0.5, -1.0, 2.0])
    np.testing.assert_allclose(model.mass_times(q, v), model.mass_matrix(q) @ v, atol=1e-12)
