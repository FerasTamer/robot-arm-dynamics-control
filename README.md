# Robot Arm Dynamics and Control

Rigid-body dynamics of a 3-DOF RRR arm written from first principles with the recursive Newton-Euler
algorithm, then used inside four torque controllers that run in closed loop against a PyBullet
simulation of the same arm. The main question is what an online-adapted model buys you when the robot
picks up an object it was not told about.

![The simulated arm holding a 1.7 kg payload](docs/scene.png)

This continues [3DOF-RRR-Robotic-Arm-Simulation-with-Trajectory-Planning](https://github.com/FerasTamer/3DOF-RRR-Robotic-Arm-Simulation-with-Trajectory-Planning).
That project is kinematics only: the arm follows its joint trajectory perfectly. Here the arm has mass,
inertia and torque limits, and a controller has to make it follow the trajectory.

## Research question and contributions

**Question.** A model-based controller such as computed torque is only as good as its model. When the
arm grasps an unknown payload, how much tracking accuracy is lost, and how much of it can be recovered
by estimating the payload online with a controller that is provably stable?

1. **Dynamics model validated against an independent engine.** RNEA, the mass matrix, and the
   Christoffel-consistent Coriolis matrix, all written from scratch. Inverse dynamics agree with
   PyBullet's to 1e-8 N·m and the mass matrix to 1e-9 over 25 random states. Free swinging conserves
   energy to 0.1 %.
2. **Four controllers compared on equal terms.** PD, PD + gravity, computed torque and Slotine-Li
   adaptive control, all at the same 20 rad/s closed-loop bandwidth.
3. **Payload adaptation.** After a 0.2 kg to 1.7 kg payload change, computed torque settles at a
   32 mm tracking error. The adaptive controller settles at 0.06 mm (about 500x lower) and estimates
   the mass as 1.698 kg.
4. **An honest limit.** When the link masses themselves are wrong (±20 %), the adaptive controller
   still tracks 10-16x better than computed torque. It does so by pushing the error into the payload
   estimate, which then becomes meaningless (0.49 kg or 0 kg instead of 0.2 kg).

## Headline results

| Scenario | PD | PD + gravity | Computed torque | Adaptive |
|---|---:|---:|---:|---:|
| Circle, exact model: RMS tool error | 29.5 mm | 2.79 mm | 0.069 mm | 0.042 mm |
| Joint sweep, exact model: RMS tool error | 49.2 mm | 8.68 mm | 0.196 mm | 0.124 mm |
| Grasps 1.7 kg: RMS tool error after settling (t ≥ 4 s) | | | 32.1 mm | **0.061 mm** |
| Link masses 20 % too high: RMS tool error | | | 4.31 mm | 0.415 mm |

All numbers come from `python experiments/benchmark.py`, which writes [`docs/results.md`](docs/results.md)
and [`docs/results.csv`](docs/results.csv). Runs are deterministic, so the numbers repeat exactly.

## The arm and its model

* Joint 1 is base yaw. Joints 2 and 3 are shoulder and elbow pitch. Link lengths are 0.30 / 0.40 /
  0.35 m and link masses 3.0 / 2.0 / 1.5 kg (uniform cylinders). A 0.2 kg gripper sits at the tool
  point. Torque limits are 60 / 120 / 60 N·m.
* **Dynamics** ([`arm/model.py`](arm/model.py)): `tau = M(q) qdd + C(q, qd) qd + g(q)`.
  - RNEA gives the inverse dynamics.
  - `M` is built column by column from RNEA with unit accelerations.
  - `C` comes from the Christoffel symbols of `M`, so `Mdot − 2C` is skew-symmetric. The adaptive
    controller's stability proof needs this, and it is tested.
* **One source of truth.** The PyBullet URDF is generated from the same `ArmParameters`. Three Bullet
  defaults would silently break the match, so they are overridden in [`arm/sim.py`](arm/sim.py):
  - inertia recomputed from collision shapes;
  - hidden velocity motors on every joint;
  - 0.04 link damping.
* **Validation** ([`tests/test_model.py`](tests/test_model.py)):
  - inverse dynamics and mass matrix match Bullet's `calculateInverseDynamics` and
    `calculateMassMatrix`;
  - they still match after the payload is changed at run time;
  - energy is conserved in 2 s of free motion;
  - FK, the Jacobian and IK are checked against Bullet and against finite differences.

## Controllers

All four are in [`arm/controllers.py`](arm/controllers.py). The error is `e = q − q_d`.

| Controller | Torque command | Needs |
|---|---|---|
| PD | `Kp (q_d − q) + Kd (qd_d − qd)` | nothing |
| PD + gravity | PD + `g(q)` | gravity model |
| Computed torque | `M(q)(qdd_d − Kd ė − Kp e) + C qd + g` | full model |
| Adaptive (Slotine & Li 1987) | `M0 qdd_r + C0 qd_r + g0 + Y m̂ − K_D s`, with `m̂̇ = −γ Yᵀ s` | model without payload |

For the adaptive controller, `s = ė + Λe`, `qd_r = qd_d − Λe` and `qdd_r = qdd_d − Λė`. The payload
enters the dynamics linearly as `Y m`, where `Y = Jᵀ (J qdd_r + J̇ qd_r + [0, 0, g])`. With
`V = ½ sᵀ M s + m̃² / (2γ)` and the skew-symmetry of `Mdot − 2C`, `V̇ = −sᵀ K_D s ≤ 0`, so `s → 0` and
the tracking error converges. The estimate is projected onto [0, 10] kg, which keeps the Lyapunov
argument valid. It converges to the true mass only when the motion is persistently exciting.

PD gains are `Kp = ω² M_ii` and `Kd = 2ω M_ii`, using the diagonal of the mass matrix at the start
pose. With ω = 20 rad/s, PD has the same nominal bandwidth as computed torque.

## Experiment 1: tracking with an exact model

The tool point follows a 15 cm vertical circle, 3 laps in 6.5 s, with a smooth speed ramp.

![Tracking error, log scale](docs/tracking_error.png)

* **Gravity is most of PD's error.** Compensating it cuts the error 10x (29.5 to 2.8 mm).
  Compensating the full dynamics cuts it another 40x.
* **Why the error isn't zero with an exact model.** The controller runs at 1 kHz with torque held
  constant over each step, and Bullet's integrator differs from the continuous-time model.
* **Why adaptive beats computed torque here.** Adaptive is 40 % lower even though there is nothing
  to adapt. That comes from its feedback structure (`K_D s` on top of the model terms), which gives
  higher effective gains. It is not an advantage of adaptation, and it should not be read as one.

## Experiment 2: an unknown payload

At t = 2 s the arm grasps 1.7 kg, 8.5x its nominal payload. Computed torque keeps using its 0.2 kg
model. The adaptive controller starts from the same 0.2 kg guess.

![Payload step](docs/payload_adaptation.png)

* **Computed torque.** The arm sags under the load, and the error settles at 25-38 mm for the rest
  of the run.
* **Adaptive.** The error peaks at 6 mm right after the grasp. The estimate reaches 1.67 kg within
  2 s, and the error settles at 0.06 mm. The final estimate is 1.698 kg against 1.7 kg true.

## Experiment 3: when the rest of the model is wrong

Every link mass in the controller's model is scaled by 0.8-1.2, while the simulated robot stays the
same.

![Model error](docs/model_error.png)

* **Tracking.** The adaptive controller stays 10-16x better than computed torque across the range.
  It is still 5-10x worse than with an exact model.
* **The payload estimate.** This is the catch. The controller can only adjust one number, so it
  uses the payload estimate to absorb the link-mass error. The estimate becomes 0.49 kg when the
  links are modelled 20 % too light. When they are modelled 20 % too heavy, it hits the 0 kg
  projection bound.
* **What this means.** Good tracking here does **not** mean the estimate is a correct mass
  measurement. Learning the link parameters too would need the full linear-in-parameters regressor
  (10 inertial parameters per link) and much richer excitation.

## Engineering notes

* **Speed.** Profiling showed that `np.cross` took 90 % of the run time: it is general-purpose and
  about 30x slower than writing the product out for single 3-vectors.
  - A hand-written cross product cut one RNEA from 0.94 ms to 0.18 ms.
  - Computing `C(q, qd)·v` from directional derivatives of `M(q)·v` needs 10 RNEA calls instead of
    18 for the full Christoffel matrix.
  - Together these cut one adaptive control step from 20.5 ms to 2.0 ms. The adaptive benchmark run
    dropped from 137 s to 14 s, with results identical to 10⁻³ mm.
* **Real time.** The adaptive controller now runs at about 0.47x real time in pure Python, so
  `demo.py` plays at roughly half speed. A real 1 kHz loop would need C++, or a closed-form
  `C(q, qd)` for this specific arm.
* **Regressor test.** The regressor treats the payload as an ideal point mass, while the model gives
  it a 2 × 10⁻⁶ kg·m² inertia. The test tolerance reflects that 3 × 10⁻⁶ N·m difference.

## Limitations

* **Simulation only.** There is no friction, sensor noise, encoder quantisation, actuator dynamics or
  communication delay. Every one of these would raise the errors above. The sub-millimetre numbers
  compare controllers with each other; they are not a prediction for hardware.
* **Exact state feedback.** The controller reads q and qd from the simulator.
* **One unknown parameter.** Only the payload mass is adapted (see Experiment 3).
* **Bullet as reference.** It is an independent implementation of rigid-body dynamics, but it is
  still a simulator. The validation shows that the two agree, not that either matches a physical arm.

## Running it

```bash
pip install -r requirements.txt
python demo.py                          # PyBullet GUI: adaptive controller, payload grasped at t = 2 s
python demo.py --controller ctc         # same with computed torque: watch it sag
python experiments/benchmark.py         # ~3 min: every figure and number in this README

pip install -r requirements-dev.txt
pytest                                  # 37 tests, ~12 s
ruff check . && ruff format --check .
```

## Layout

```
arm/model.py         RNEA, M, C (Christoffel), gravity, energy, FK/IK/Jacobian, payload regressor
arm/sim.py           PyBullet arm built from the same parameters (torque control, no hidden damping)
arm/controllers.py   PD, PD + gravity, computed torque, Slotine-Li adaptive
arm/trajectory.py    joint-space quintic sweep, Cartesian circle with IK and Jacobian rates
arm/run.py           closed-loop runner: payload events, logging, metrics
demo.py              interactive PyBullet demo
experiments/         benchmark that generates docs/
tests/               model validation against Bullet, controllers, closed-loop runs
```

## References

* J. J. E. Slotine and W. Li, "On the adaptive control of robot manipulators," *Int. J. Robotics
  Research*, 6(3), 1987.
* M. Takegaki and S. Arimoto, "A new feedback method for dynamic control of manipulators," *J. Dyn.
  Sys., Meas., Control*, 103(2), 1981.
* B. Siciliano, L. Sciavicco, L. Villani, G. Oriolo, *Robotics: Modelling, Planning and Control*,
  Springer, 2009 (chapters 7-8: dynamics and motion control).
