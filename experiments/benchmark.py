"""Controller benchmark: regenerates every figure and number in the README.

    python experiments/benchmark.py        # ~3 min; writes docs/*.png, docs/results.md, docs/results.csv

Experiments
1. Tracking - Cartesian circle and joint-space sweep, four controllers, exact model.
2. Payload step - the arm grasps 1.7 kg at t = 2 s; computed torque (told 0.2 kg) vs adaptive.
3. Model error - every link mass in the controller's model scaled by 0.8 ... 1.2 (true robot fixed).
"""

from __future__ import annotations

import csv
import logging
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from arm.controllers import PD, AdaptiveComputedTorque, ComputedTorque, Controller, PDGravity  # noqa: E402
from arm.model import ArmModel, ArmParameters  # noqa: E402
from arm.run import PayloadEvent, RunConfig, RunResult, run  # noqa: E402
from arm.sim import ArmSim, SimConfig  # noqa: E402
from arm.trajectory import DEFAULT_SWEEP, CartesianCircle, QuinticSweep  # noqa: E402

LOG = logging.getLogger("benchmark")
DOCS = Path(__file__).resolve().parents[1] / "docs"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"
COLOURS = {"PD": YELLOW, "PD + gravity": AQUA, "Computed torque": ORANGE, "Adaptive (Slotine-Li)": BLUE}

ROBOT = ArmParameters()  # true robot: 0.2 kg tool/gripper at the tool point
PD_BANDWIDTH = 20.0  # rad/s, same closed-loop bandwidth as computed torque
PAYLOAD_EVENT = PayloadEvent(time=2.0, mass=1.7)
MASS_FACTORS = (0.8, 0.9, 1.0, 1.1, 1.2)
GRASPED_FOR_PICTURE = 1.7


def controllers(params: ArmParameters) -> list[Controller]:
    """The four controllers, each given a model built from ``params`` (which may be wrong)."""
    model, bare = ArmModel(params), ArmModel(params.with_payload(0.0))
    # Independent-joint PD tuned with the diagonal inertia at the start pose: same 20 rad/s bandwidth.
    m0 = np.diag(model.mass_matrix(DEFAULT_SWEEP[0]))
    kp, kd = PD_BANDWIDTH**2 * m0, 2 * PD_BANDWIDTH * m0
    return [
        PD(kp, kd),
        PDGravity(model, kp, kd),
        ComputedTorque(model, natural_frequency=PD_BANDWIDTH),
        AdaptiveComputedTorque(bare, initial_payload=params.payload),
    ]


def timed_run(controller: Controller, trajectory, config: RunConfig | None = None) -> tuple[RunResult, float]:
    start = time.perf_counter()
    result = run(controller, trajectory, config)
    return result, time.perf_counter() - start


def tracking_experiment() -> tuple[list[dict], dict[str, RunResult]]:
    nominal = ArmModel(ROBOT)
    rows, circle = [], {}
    for scenario, trajectory in (
        ("circle", CartesianCircle(nominal)),
        ("sweep", QuinticSweep(DEFAULT_SWEEP, 1.0)),
    ):
        for controller in controllers(ROBOT):
            result, seconds = timed_run(controller, trajectory)
            m = result.metrics
            rows.append(
                {
                    "experiment": "tracking",
                    "scenario": scenario,
                    "controller": controller.name,
                    "rms_tool_error_mm": m.rms_tool_error_mm,
                    "max_tool_error_mm": m.max_tool_error_mm,
                    "rms_joint_error_deg": m.rms_joint_error_deg,
                    "rms_torque_Nm": " / ".join(f"{v:.1f}" for v in m.rms_torque),
                    "saturated_fraction": m.saturated_fraction,
                    "realtime_factor": trajectory.duration / seconds,
                }
            )
            LOG.info(
                "%s %-22s RMS %.3f mm  max %.2f mm  (%.1f s)",
                scenario,
                controller.name,
                m.rms_tool_error_mm,
                m.max_tool_error_mm,
                seconds,
            )
            if scenario == "circle":
                circle[controller.name] = result
    return rows, circle


def payload_experiment() -> tuple[list[dict], dict[str, RunResult]]:
    trajectory = CartesianCircle(ArmModel(ROBOT), laps=4)
    config = RunConfig(payload_events=(PAYLOAD_EVENT,))
    rows, results = [], {}
    for controller in controllers(ROBOT)[2:]:
        result, _ = timed_run(controller, trajectory, config)
        after = result.time >= PAYLOAD_EVENT.time + 2.0  # settled window: from 2 s after the grasp
        error_mm = 1000 * np.linalg.norm(result.tool - result.tool_ref, axis=1)
        rows.append(
            {
                "experiment": "payload",
                "scenario": f"{ROBOT.payload} -> {PAYLOAD_EVENT.mass} kg at t = {PAYLOAD_EVENT.time} s",
                "controller": controller.name,
                "rms_tool_error_mm": result.metrics.rms_tool_error_mm,
                "max_tool_error_mm": result.metrics.max_tool_error_mm,
                "rms_tool_error_settled_mm": float(np.sqrt(np.mean(error_mm[after] ** 2))),
                "final_payload_estimate_kg": result.metrics.final_payload_estimate,
            }
        )
        LOG.info(
            "payload %-22s RMS %.3f mm  settled %.3f mm  estimate %s",
            controller.name,
            rows[-1]["rms_tool_error_mm"],
            rows[-1]["rms_tool_error_settled_mm"],
            result.metrics.final_payload_estimate,
        )
        results[controller.name] = result
    return rows, results


def model_error_experiment() -> list[dict]:
    trajectory = CartesianCircle(ArmModel(ROBOT))
    rows = []
    for factor in MASS_FACTORS:
        for controller in controllers(ROBOT.scaled_masses(factor))[2:]:
            result, _ = timed_run(controller, trajectory)
            rows.append(
                {
                    "experiment": "model_error",
                    "scenario": f"link masses x{factor}",
                    "mass_factor": factor,
                    "controller": controller.name,
                    "rms_tool_error_mm": result.metrics.rms_tool_error_mm,
                    "max_tool_error_mm": result.metrics.max_tool_error_mm,
                    "final_payload_estimate_kg": result.metrics.final_payload_estimate,
                }
            )
            LOG.info(
                "mass x%.1f %-22s RMS %.3f mm  estimate %s",
                factor,
                controller.name,
                result.metrics.rms_tool_error_mm,
                result.metrics.final_payload_estimate,
            )
    return rows


# --- figures ---------------------------------------------------------------------------------


def _style() -> None:
    plt.rcParams.update(
        {
            "axes.edgecolor": INK_2,
            "axes.labelcolor": INK,
            "axes.titlecolor": INK,
            "axes.titleweight": "bold",
            "axes.titlesize": 11,
            "axes.titlelocation": "left",
            "axes.grid": True,
            "grid.color": GRID,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "legend.frameon": False,
            "lines.linewidth": 2,
        }
    )


def _tool_error_mm(result: RunResult) -> np.ndarray:
    return 1000 * np.linalg.norm(result.tool - result.tool_ref, axis=1)


def tracking_figure(circle: dict[str, RunResult]) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(10, 5))
    for name, result in circle.items():
        error = np.maximum(_tool_error_mm(result), 1e-4)
        ax.plot(result.time, error, color=COLOURS[name], label=name)
        ax.annotate(
            name,
            (result.time[-1], error[-1]),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
            color=INK,
        )
    ax.set_yscale("log")
    ax.set(
        xlabel="time (s)",
        ylabel="tool-point error (mm, log scale)",
        title="Tracking a 15 cm circle (exact model, 20 rad/s bandwidth for all controllers)",
    )
    ax.set_xlim(0, circle[next(iter(circle))].time[-1] * 1.22)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=4, fontsize=9)
    fig.tight_layout()
    return fig


def payload_figure(results: dict[str, RunResult]) -> plt.Figure:
    fig, (ax_err, ax_mass) = plt.subplots(
        2, 1, figsize=(10, 7), sharex=True, gridspec_kw={"height_ratios": [3, 2]}
    )
    for name, result in results.items():
        ax_err.plot(result.time, _tool_error_mm(result), color=COLOURS[name], label=name)
    ax_err.axvline(PAYLOAD_EVENT.time, color=INK_2, lw=1, ls=":")
    ax_err.annotate(
        f"grasps {PAYLOAD_EVENT.mass} kg",
        (PAYLOAD_EVENT.time, ax_err.get_ylim()[1] * 0.92),
        xytext=(5, 0),
        textcoords="offset points",
        fontsize=9,
        color=INK_2,
    )
    ax_err.set(ylabel="tool-point error (mm)", title="Unknown payload: computed torque vs adaptive control")
    ax_err.legend(loc="center right", fontsize=9)
    adaptive = results["Adaptive (Slotine-Li)"]
    ax_mass.plot(adaptive.time, adaptive.payload, color=INK_2, ls="--", lw=1.5, label="true payload")
    ax_mass.plot(adaptive.time, adaptive.payload_estimate, color=BLUE, label="adaptive estimate")
    ax_mass.axhline(ROBOT.payload, color=ORANGE, lw=1.5, label="computed torque's fixed model value")
    ax_mass.set(xlabel="time (s)", ylabel="payload (kg)", title="Payload estimate")
    ax_mass.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    return fig


def model_error_figure(rows: list[dict]) -> plt.Figure:
    fig, (ax_err, ax_est) = plt.subplots(1, 2, figsize=(11, 4.5))
    for name in ("Computed torque", "Adaptive (Slotine-Li)"):
        sel = [r for r in rows if r["controller"] == name]
        ax_err.plot(
            [r["mass_factor"] for r in sel],
            [r["rms_tool_error_mm"] for r in sel],
            "o-",
            color=COLOURS[name],
            ms=8,
            label=name,
        )
    ax_err.set_yscale("log")
    ax_err.set(
        xlabel="model link mass / true link mass",
        ylabel="RMS tool error (mm, log scale)",
        title="Wrong link masses in the model",
    )
    ax_err.legend(loc="upper center", fontsize=9)
    sel = [r for r in rows if r["controller"] == "Adaptive (Slotine-Li)"]
    ax_est.plot(
        [r["mass_factor"] for r in sel], [r["final_payload_estimate_kg"] for r in sel], "o-", color=BLUE, ms=8
    )
    ax_est.axhline(ROBOT.payload, color=INK_2, ls="--", lw=1.5)
    ax_est.annotate(
        f"true payload {ROBOT.payload} kg",
        (0.8, ROBOT.payload),
        xytext=(0, 6),
        textcoords="offset points",
        fontsize=9,
        color=INK_2,
    )
    ax_est.set(
        xlabel="model link mass / true link mass",
        ylabel="final payload estimate (kg)",
        title="Adaptive estimate absorbs the link-mass error",
    )
    fig.tight_layout()
    return fig


def render_scene() -> None:
    """A still of the PyBullet scene (TinyRenderer, no GUI needed) for the README."""
    import pybullet as p
    import pybullet_data

    trajectory = CartesianCircle(ArmModel(ROBOT))
    with ArmSim(SimConfig(ROBOT), q0=trajectory(1.6).q) as sim:
        client = sim.client
        p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=client)
        p.loadURDF("plane.urdf", physicsClientId=client)
        sim.set_payload(GRASPED_FOR_PICTURE)  # turns the payload block red, as in demo.py
        view = p.computeViewMatrixFromYawPitchRoll(
            [0.22, 0.0, 0.32], 1.15, 50, -22, 0, 2, physicsClientId=client
        )
        proj = p.computeProjectionMatrixFOV(45, 4 / 3, 0.05, 5.0, physicsClientId=client)
        _, _, rgba, _, _ = p.getCameraImage(
            800,
            600,
            view,
            proj,
            renderer=p.ER_TINY_RENDERER,
            shadow=1,
            lightDirection=[1, 1, 3],
            physicsClientId=client,
        )
    plt.imsave(DOCS / "scene.png", np.reshape(rgba, (600, 800, 4))[:, :, :3].astype(np.uint8))


# --- output ----------------------------------------------------------------------------------


def _fmt(value) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.3g}" if abs(value) < 1000 else f"{value:.0f}"
    return str(value)


def write_results(rows: list[dict]) -> None:
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with (DOCS / "results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, restval="")
        writer.writeheader()
        writer.writerows(rows)
    lines = ["# Generated by experiments/benchmark.py - do not edit by hand", ""]
    for experiment in dict.fromkeys(r["experiment"] for r in rows):
        sel = [r for r in rows if r["experiment"] == experiment]
        cols = [k for k in fields if k != "experiment" and any(k in r for r in sel)]
        lines += [f"## {experiment}", "", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        lines += ["| " + " | ".join(_fmt(r.get(c)) for c in cols) + " |" for r in sel]
        lines.append("")
    (DOCS / "results.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    _style()
    DOCS.mkdir(exist_ok=True)
    tracking_rows, circle = tracking_experiment()
    tracking_figure(circle).savefig(DOCS / "tracking_error.png", dpi=110, bbox_inches="tight")
    payload_rows, payload_results = payload_experiment()
    payload_figure(payload_results).savefig(DOCS / "payload_adaptation.png", dpi=110, bbox_inches="tight")
    mass_rows = model_error_experiment()
    model_error_figure(mass_rows).savefig(DOCS / "model_error.png", dpi=110, bbox_inches="tight")
    write_results(tracking_rows + payload_rows + mass_rows)
    render_scene()
    plt.close("all")
    LOG.info("wrote %s", DOCS)


if __name__ == "__main__":
    main()
