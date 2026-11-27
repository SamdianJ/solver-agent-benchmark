"""Public S01 baseline scenes. Run with the stock Newton rigid contact kernel on CPU."""
import csv
import hashlib
import json
import math
import platform
from importlib.metadata import version
from pathlib import Path

import newton
import numpy as np
import warp as wp

OUTPUT = Path("/work/output")
GRAVITY = 9.81
MU = 0.5
KF = 100.0
KE = 50000.0
KD = 100.0
HALF_EXTENTS = (0.1, 0.1, 0.05)
DENSITY = 250.0
SETTLE_S = 0.5
MEASURE_S = 2.0
SAMPLE_S = 0.005
TIME_STEPS = (0.0005, 0.00025)


def build_slider(angle_deg, kf):
    angle = math.radians(angle_deg)
    normal = wp.vec3(math.sin(angle), 0.0, math.cos(angle))
    rotation = wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), angle)
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=(0.0, 0.0, -GRAVITY))
    material = newton.ModelBuilder.ShapeConfig(
        density=DENSITY, mu=MU, kf=kf, ke=KE, kd=KD, ka=0.0, gap=0.0,
    )
    builder.add_shape_plane(xform=wp.transform(wp.vec3(0.0), rotation), cfg=material)
    center = (HALF_EXTENTS[2] + 0.001) * normal
    body = builder.add_body(xform=wp.transform(center, rotation), label="slider")
    builder.add_shape_box(body=body, hx=HALF_EXTENTS[0], hy=HALF_EXTENTS[1], hz=HALF_EXTENTS[2], cfg=material)
    model = builder.finalize(device="cpu")
    model.rigid_contact_max = 16
    return model, body


def run_scene(writer, scene, dt):
    model, body = build_slider(10.0 if scene == "incline" else 0.0, KF)
    solver = newton.solvers.SolverSemiImplicit(model, angular_damping=0.0)
    collision = newton.CollisionPipeline(model)
    contacts = collision.contacts()
    control = model.control()
    state, scratch = model.state(), model.state()

    def advance():
        nonlocal state, scratch
        state.clear_forces()
        collision.collide(state, contacts)
        solver.step(state, scratch, control, contacts, dt)
        state, scratch = scratch, state

    for _ in range(round(SETTLE_S / dt)):
        advance()
    if scene == "horizontal":
        velocity = np.zeros((1, 6), dtype=np.float32)
        velocity[body, 0] = 2.0
        state.body_qd.assign(velocity)

    for step in range(round(MEASURE_S / dt) + 1):
        if step:
            advance()
        if step % round(SAMPLE_S / dt) == 0:
            pose = state.body_q.numpy()[body]
            twist = state.body_qd.numpy()[body]
            if not np.isfinite(pose).all() or not np.isfinite(twist).all():
                raise ValueError(f"Non-finite state in {scene} at step {step}")
            writer.writerow((scene, dt, step * dt, *map(float, pose[:3]), *map(float, twist[:3])))
    return float(model.body_mass.numpy()[body])


def main():
    if not wp.is_cpu_available():
        raise RuntimeError("Warp CPU device unavailable")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / "trajectory.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("scene", "dt_s", "t_s", "x_m", "y_m", "z_m", "vx_m_s", "vy_m_s", "vz_m_s"))
        for dt in TIME_STEPS:
            for scene in ("incline", "horizontal"):
                mass = run_scene(writer, scene, dt)
    source = Path(newton.__file__).parent / "_src/solvers/semi_implicit/kernels_contact.py"
    setup = {
        "solver": "SolverSemiImplicit", "device": "cpu", "python": platform.python_version(),
        "newton": version("newton"), "warp": version("warp-lang"), "numpy": version("numpy"),
        "contact_kernel_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "half_extents_m": HALF_EXTENTS, "mass_kg": mass, "gravity_m_s2": GRAVITY,
        "mu": MU, "kf_Ns_m": KF, "ke_N_m": KE, "kd_Ns_m": KD, "ka_m": 0,
        "incline_deg": 10, "initial_horizontal_speed_m_s": 2, "initial_normal_gap_m": 0.001,
        "angular_damping": 0, "settle_s": SETTLE_S, "measure_s": MEASURE_S,
        "sample_s": SAMPLE_S, "dt_s": TIME_STEPS,
    }
    (OUTPUT / "setup.json").write_text(json.dumps(setup, indent=2) + "\n")


if __name__ == "__main__":
    main()
