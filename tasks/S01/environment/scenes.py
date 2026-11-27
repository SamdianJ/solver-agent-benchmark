"""Public S01 simulation. Times and lengths are in SI units."""
import argparse
import csv
import math
from pathlib import Path

import newton
import numpy as np
import warp as wp

G = 9.81
HALF = (0.1, 0.1, 0.05)
KNOTS = ((0, 0), (.5, .5), (1.5, .5), (2.4, 1.4), (2.5, 1.4), (2.7, 0), (3.5, 0))
FIELDS = ("t_s", "command_N", "step_force_N", "x_m", "y_m", "z_m", "vx_m_s", "vy_m_s", "vz_m_s", "bottom_m")


def command(t):
    sign = 1.0 if t < 3.5 else -1.0
    local = t if sign > 0 else t - 3.5
    for (start, a), (end, b) in zip(KNOTS, KNOTS[1:]):
        if local <= end:
            return sign * (a + (b-a) * (local-start)/(end-start))
    return 0.0


def run(args, scene, dt, output):
    angle = math.radians(args.angle if scene == "incline" else 0.)
    normal = wp.vec3(math.sin(angle), 0., math.cos(angle))
    rot = wp.quat_from_axis_angle(wp.vec3(0., 1., 0.), angle)
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=(0.,0.,-G))
    material = newton.ModelBuilder.ShapeConfig(density=args.mass / .004, mu=args.mu, kf=100., ke=50000., kd=100., ka=0., gap=0.)
    builder.add_shape_plane(xform=wp.transform(wp.vec3(0.), rot), cfg=material)
    body = builder.add_body(xform=wp.transform(.051 * normal, rot), label="slider")
    builder.add_shape_box(body=body, hx=HALF[0], hy=HALF[1], hz=HALF[2], cfg=material)
    model = builder.finalize(device="cpu")
    model.rigid_contact_max = 16
    collision = newton.CollisionPipeline(model, contact_matching="latest", contact_matching_pos_threshold=.002)
    solver = newton.solvers.SolverSemiImplicit(model, angular_damping=0.)
    state, scratch = model.state(), model.state()
    contacts, control = collision.contacts(), model.control()
    wrench = np.zeros((model.body_count, 6), dtype=np.float32)
    mass = float(model.body_mass.numpy()[body])
    if not math.isclose(mass, args.mass, rel_tol=1e-6):
        raise ValueError("Unexpected model mass")
    limit = mass * args.mu * G

    def advance(force):
        nonlocal state, scratch
        state.clear_forces()
        if scene == "push":
            wrench[body, 0] = force
            state.body_f.assign(wrench)
        collision.collide(state, contacts)
        solver.step(state, scratch, control, contacts, dt)
        state, scratch = scratch, state

    for _ in range(round(.5 / dt)):
        advance(0.)
    if scene == "horizontal":
        velocity = np.zeros((model.body_count, 6), dtype=np.float32)
        velocity[body, 0] = args.speed
        state.body_qd.assign(velocity)
    last = round((7 if scene == "push" else 2) / dt)
    stride = 1 if scene == "push" else round(.005 / dt)
    with (output / f"{scene}.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(FIELDS)
        for i in range(last + 1):
            t = i * dt
            applied = limit * command(t - dt/2) if i and scene == "push" else 0.
            if i:
                advance(applied)
            if i % stride:
                continue
            pose = state.body_q.numpy()[body]
            velocity = state.body_qd.numpy()[body]
            if not np.isfinite(pose).all() or not np.isfinite(velocity).all():
                raise ValueError("Non-finite rigid-body state")
            # Support radius along the plane normal for the oriented box.
            local = wp.quat_rotate_inv(wp.quat(*map(float, pose[3:])), normal)
            radius = sum(a * abs(local[j]) for j, a in enumerate(HALF))
            bottom = pose[0]*math.sin(angle) + pose[2]*math.cos(angle) - radius
            writer.writerow((t, limit*command(t) if scene == "push" else 0., applied,
                             *map(float, pose[:3]), *map(float, velocity[:3]), float(bottom)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("/tmp/s01-public"))
    parser.add_argument("--dt", type=float, nargs="+", default=[.0005, .00025])
    parser.add_argument("--mu", type=float, default=.5)
    parser.add_argument("--mass", type=float, default=1.)
    parser.add_argument("--angle", type=float, default=10.)
    parser.add_argument("--speed", type=float, default=2.)
    args = parser.parse_args()
    for dt in args.dt:
        dest = args.out / format(dt, ".12g")
        dest.mkdir(parents=True, exist_ok=True)
        for scene in ("incline", "horizontal", "push"):
            run(args, scene, dt, dest)
        print(f"Saved {dest}", flush=True)


if __name__ == "__main__":
    main()
