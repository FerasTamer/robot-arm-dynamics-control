"""Joint-space tracking controllers.

Every controller maps (time, measured q, measured qd, reference) to joint torques. The model-based
ones receive their *own* :class:`ArmModel`, which may differ from the simulated robot - that is how
model error and unknown payloads are studied.

* :class:`PD` - independent joint PD, no model.
* :class:`PDGravity` - PD plus gravity compensation (Takegaki & Arimoto 1981).
* :class:`ComputedTorque` - feedback linearisation: tau = M(q)(qdd_d + Kd e_dot + Kp e) + C qd + g.
  With an exact model the error obeys e_ddot + Kd e_dot + Kp e = 0.
* :class:`AdaptiveComputedTorque` - Slotine & Li (1987) with the payload mass estimated online:

      s = e_dot + Lambda e,  qd_r = qd_d - Lambda e,  qdd_r = qdd_d - Lambda e_dot   (e = q - q_d)
      tau = M0 qdd_r + C0 qd_r + g0 + Y m_hat - K_D s
      m_hat_dot = -gamma Y^T s

  With V = 1/2 s^T M s + m_tilde^2 / (2 gamma) and the skew-symmetry of Mdot - 2C,
  V_dot = -s^T K_D s <= 0, so s -> 0 and hence e -> 0 (Barbalat). The payload estimate converges to the
  true mass when the motion is persistently exciting.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from arm.model import ArmModel
from arm.trajectory import Reference


def _diag(values: float | Sequence[float]) -> np.ndarray:
    arr = np.broadcast_to(np.asarray(values, dtype=float), (3,))
    if np.any(arr < 0):
        raise ValueError("gains must be non-negative")
    return np.diag(arr)


class Controller:
    name = "controller"

    def reset(self) -> None:
        """Clear any internal state before a new run."""

    def command(self, t: float, q: np.ndarray, qd: np.ndarray, ref: Reference, dt: float) -> np.ndarray:
        raise NotImplementedError

    @property
    def payload_estimate(self) -> float | None:
        return None


class PD(Controller):
    name = "PD"

    def __init__(self, kp, kd) -> None:
        self.kp, self.kd = _diag(kp), _diag(kd)

    def command(self, t, q, qd, ref, dt):
        return self.kp @ (ref.q - q) + self.kd @ (ref.qd - qd)


class PDGravity(PD):
    name = "PD + gravity"

    def __init__(self, model: ArmModel, kp, kd) -> None:
        super().__init__(kp, kd)
        self.model = model

    def command(self, t, q, qd, ref, dt):
        return super().command(t, q, qd, ref, dt) + self.model.gravity(q)


class ComputedTorque(Controller):
    name = "Computed torque"

    def __init__(self, model: ArmModel, natural_frequency: float = 20.0, damping_ratio: float = 1.0) -> None:
        if natural_frequency <= 0 or damping_ratio <= 0:
            raise ValueError("natural_frequency and damping_ratio must be positive")
        self.model = model
        self.kp = natural_frequency**2
        self.kd = 2 * damping_ratio * natural_frequency

    def command(self, t, q, qd, ref, dt):
        v = ref.qdd + self.kd * (ref.qd - qd) + self.kp * (ref.q - q)
        return self.model.mass_matrix(q) @ v + self.model.bias(q, qd)


@dataclass(frozen=True)
class AdaptiveGains:
    lam: float = 20.0  # 1/s, sliding-surface slope
    kd: tuple[float, float, float] = (40.0, 40.0, 10.0)  # N m s/rad
    gamma: float = 2.0  # adaptation gain, kg / (N m rad/s s)
    max_payload: float = 10.0  # projection bounds for the estimate, kg

    def __post_init__(self) -> None:
        if self.lam <= 0 or self.gamma <= 0 or min(self.kd) <= 0 or self.max_payload <= 0:
            raise ValueError("adaptive gains must be positive")


class AdaptiveComputedTorque(Controller):
    """Slotine-Li adaptive control. ``model`` is the arm *without* payload; the payload is learned."""

    name = "Adaptive (Slotine-Li)"

    def __init__(self, model: ArmModel, initial_payload: float, gains: AdaptiveGains | None = None) -> None:
        if model.params.payload != 0.0:
            raise ValueError("pass the arm model without payload: the controller estimates it")
        self.model = model
        self.gains = gains or AdaptiveGains()
        self.initial_payload = initial_payload
        self.m_hat = initial_payload
        self._kd = _diag(self.gains.kd)

    def reset(self) -> None:
        self.m_hat = self.initial_payload

    @property
    def payload_estimate(self) -> float:
        return self.m_hat

    def command(self, t, q, qd, ref, dt):
        lam = self.gains.lam
        e, e_dot = q - ref.q, qd - ref.qd
        s = e_dot + lam * e
        qd_r = ref.qd - lam * e
        qdd_r = ref.qdd - lam * e_dot
        m = self.model
        y = m.payload_regressor(q, qd, qd_r, qdd_r)
        # M qdd_r + g in one RNEA call (zero velocity), plus the Christoffel C qd_r.
        tau = m.rnea(q, np.zeros_like(q), qdd_r) + m.coriolis_times(q, qd, qd_r)
        tau = tau + y * self.m_hat - self._kd @ s
        # Adaptation law with projection onto [0, max_payload] (keeps the Lyapunov argument valid).
        self.m_hat = float(np.clip(self.m_hat - self.gains.gamma * (y @ s) * dt, 0.0, self.gains.max_payload))
        return tau
