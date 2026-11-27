"""Apply a bidirectional horizontal force at the COM of the public S01 slider."""
import csv

import newton
import numpy as np

import baseline as scene

# Local time in seconds, commanded load as a fraction of mu*m*g.
KNOTS = ((0.0, 0.0), (0.5, 0.5), (1.5, 0.5), (2.4, 1.4),
         (2.5, 1.4), (2.7, 0.0), (3.5, 0.0))
CYCLE_S = KNOTS[-1][0]


def command(t):
    direction = 1.0 if t < CYCLE_S else -1.0
    local = t if direction > 0 else t - CYCLE_S
    for (start, a), (end, b) in zip(KNOTS, KNOTS[1:]):
        if local <= end:
            return direction * (a + (b - a) * (local - start) / (end - start))
    return 0.0


def simulate(writer, dt):
    model, body = scene.build_slider(0.0, scene.KF)
    solver = newton.solvers.SolverSemiImplicit(model, angular_damping=0.0)
    collision = newton.CollisionPipeline(model)
    contacts = collision.contacts()
    control = model.control()
    state, target = model.state(), model.state()
    limit = scene.MU * float(model.body_mass.numpy()[body]) * scene.GRAVITY
    wrench = np.zeros((model.body_count, 6), dtype=np.float32)

    def advance(force):
        nonlocal state, target
        state.clear_forces()
        wrench[body, 0] = force
        state.body_f.assign(wrench)
        collision.collide(state, contacts)
        solver.step(state, target, control, contacts, dt)
        state, target = target, state

    for _ in range(round(scene.SETTLE_S / dt)):
        advance(0.0)
    for i in range(round(2 * CYCLE_S / dt) + 1):
        t = i * dt
        if i:
            advance(limit * command((i - 0.5) * dt))
        pos = state.body_q.numpy()[body]
        vel = state.body_qd.numpy()[body]
        if not np.isfinite(pos).all() or not np.isfinite(vel).all():
            raise ValueError(f"Non-finite state at dt={dt}, t={t}")
        writer.writerow((dt, t, limit * command(t), float(wrench[body, 0]),
                         *map(float, pos[:3]), *map(float, vel[:3])))


if __name__ == "__main__":
    scene.OUTPUT.mkdir(parents=True, exist_ok=True)
    with (scene.OUTPUT / "push.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("dt_s", "t_s", "command_N", "step_force_N", "x_m", "y_m", "z_m",
                         "vx_m_s", "vy_m_s", "vz_m_s"))
        for step in scene.TIME_STEPS:
            simulate(writer, step)
