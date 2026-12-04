"""S06 variational contract: the state a step returns must minimize the incremental potential the
solver exposes, and that potential must be a real inertia + gravity + contact + friction energy.

The verifier probes a few steps of every scene through Solver.potential(pos, quat), which returns
the energy of the step just taken at any configuration, its gradient (N, 6) and its Newton
Hessian (6N, 6N): per body the centre-of-mass translation and a world-frame rotation vector
applied on the left. At each probed step:

Hard checks (a failure zeroes the scene; they separate a real potential from a stand-in):
- outputs have the right shapes, are finite, and potential() leaves state() unchanged;
- consistency: the gradient minus the translational inertia term the verifier computes itself,
  m (x - x_hat) / h^2 with x_hat = x_n + h v_n + h^2 g, equals minus the reported contact force;
- locality: a body farther than CLEARANCE from everything (exact geometry) at both ends of the
  step has no contact gradient;
- lift-off: a body resting on the ground alone, lifted by 5 mm and by 10 mm, has the same
  non-inertial energy at both heights (its contact energy is gone), not more than at rest.

Soft checks (the fraction of passes multiplies the scene score; converged real solvers pass):
- stationarity: the Newton step -H^-1 grad at the returned state is below NEWTON_TOL (scaled
  distance; a gradient threshold would be meaningless with stiff barriers);
- global Newton: from a perturbed state the verifier's own Newton iteration on (E, grad, Hess),
  with backtracking, returns to within RETURN_TOL of the solver's state; the Hessian is symmetric and PSD.

Diagnostic only (reported, not scored): energy differences against the Simpson integral of the
gradient. Smoothed friction varies on the scale eps_v h (about 1e-6 m), below what float32
geometry resolves, and an inconsistent gradient already makes the verifier's Newton line search fail.
"""
import math

import numpy as np

import geometry as G

CLEARANCE = 2.5e-3  # m; the instructions say contact energy vanishes beyond 2 mm
LIFT = (5e-3, 10e-3)  # m
LIFT_CLEARANCE = 15e-3  # m to every other body for the lift-off test
CONSISTENT = 1e-3  # of m |g| plus of |F|
FD_STEP = 1e-5  # m (rotations scaled by the body radius)
FD_TOL = 1e-3  # of |grad . direction| + 1e-2 m |g|
PERTURB = (2e-4, 5e-5, 1e-5)  # m, tried in turn until the energy is finite
NEWTON_ITERATIONS = 60
NEWTON_TOL = 1e-6  # m (rotations scaled by the body radius): length of the Newton step at the returned state
RETURN_TOL = 1e-5  # m: how close the verifier's own Newton iteration must come back
# Uncertainty report: at every probe the verifier finds the minimiser of the step's potential from the
# returned state with its own Newton iterations and checks the solver's solve_error against it.
MINIMISER_TOL = 1e-10  # m: Newton step length at which the verifier takes the minimiser as found
MINIMISER_ITERATIONS = 40
UQ_SLACK, UQ_FLOOR = 2.0, 1e-8  # covered: measured <= UQ_SLACK * claimed + UQ_FLOOR
UQ_SHARP, UQ_LOOSE = 100.0, 1e-5  # sharp: claimed <= UQ_SHARP * measured + UQ_LOOSE


class ContractError(ValueError):
    pass


def quat_mul(a, b):
    ax, ay, az, aw = np.moveaxis(a, -1, 0)
    bx, by, bz, bw = np.moveaxis(b, -1, 0)
    return np.stack([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz], -1)


def quat_exp(theta):
    angle = np.linalg.norm(theta, axis=-1, keepdims=True)
    half = 0.5 * angle
    scale = np.where(angle > 1e-12, np.sin(half) / np.where(angle > 1e-12, angle, 1.0), 0.5)
    return np.concatenate([theta * scale, np.cos(half)], -1)


def displace(pos, quat, delta, dyn):
    """Configuration after moving dynamic bodies by delta (N, 6): translation, left rotation vector."""
    pos, quat = pos.copy(), quat.copy()
    pos[dyn] += delta[dyn, :3]
    quat[dyn] = quat_mul(quat_exp(delta[dyn, 3:]), quat[dyn])
    return pos, quat


def distance(pos_a, quat_a, pos_b, quat_b, radius):
    """Scaled distance between two configurations of the dynamic bodies."""
    rel = quat_mul(quat_a, quat_b * np.array([-1.0, -1.0, -1.0, 1.0]))
    angle = 2.0 * np.arctan2(np.linalg.norm(rel[:, :3], axis=1), np.abs(rel[:, 3]))
    return float(np.max(np.linalg.norm(pos_a - pos_b, axis=1) + angle * radius))


class Probe:
    def __init__(self, scene, bodies, rng):
        self.scene, self.bodies, self.rng = scene, bodies, rng
        self.n = bodies.n
        self.dyn = ~bodies.static
        g = max(float(np.linalg.norm(scene.gravity)), 1.0)
        self.force = bodies.mass * g  # per-body force scale
        self.torque = self.force * bodies.radius
        self.results = []

    # --------------------------------------------------------------- channel helpers

    def evaluate(self, channel, pos, quat):
        energy, grad, hess = channel.potential(pos, quat)
        energy = float(np.asarray(energy, dtype=np.float64).reshape(()))
        grad = np.asarray(grad, dtype=np.float64)
        hess = np.asarray(hess, dtype=np.float64)
        if grad.shape != (self.n, 6) or hess.shape != (6 * self.n, 6 * self.n):
            raise ContractError(f"potential() returned grad {grad.shape} and hess {hess.shape}, "
                                f"expected {(self.n, 6)} and {(6 * self.n, 6 * self.n)}")
        if math.isnan(energy) or energy == -math.inf:
            raise ContractError("potential() returned a NaN or -inf energy")
        if math.isfinite(energy) and not (np.isfinite(grad).all() and np.isfinite(hess).all()):
            raise ContractError("potential() returned a finite energy with a non-finite gradient or Hessian")
        return energy, grad, hess

    def scaled(self, grad):
        """Per-body gradient sizes relative to the force and torque scales."""
        return np.maximum(np.linalg.norm(grad[:, :3], axis=1) / self.force,
                          np.linalg.norm(grad[:, 3:], axis=1) / self.torque)[self.dyn]

    def clearance(self, pos, quat):
        """Smallest exact distance [m] from each body to any other body or the ground."""
        rot = G.quat_to_matrix(quat)
        origin = pos - np.einsum("nij,nj->ni", rot, self.bodies.com_local)
        world = [self.bodies.samples[i] @ rot[i].T + origin[i] for i in range(self.n)]
        gap = np.full(self.n, np.inf)
        other = np.full(self.n, np.inf)
        for i in range(self.n):
            if self.scene.ground:
                gap[i] = min(gap[i], float(world[i][:, 2].min()))
            for j in range(self.n):
                if i == j:
                    continue
                if np.linalg.norm(pos[i] - pos[j]) > self.bodies.radius[i] + self.bodies.radius[j] + LIFT_CLEARANCE:
                    continue
                local = (world[i] - origin[j]) @ rot[j]
                d = float(G.shape_sdf(self.scene.bodies[j].shape, local).min())
                gap[i] = min(gap[i], d)
                gap[j] = min(gap[j], d)
                other[i] = min(other[i], d)
                other[j] = min(other[j], d)
        return gap, other

    # --------------------------------------------------------------- the probe

    def probe(self, channel, step, before, after, h):
        """Run every check at one step; raise ContractError on a hard failure."""
        dyn = self.dyn
        pos, quat = after["pos"], after["quat"]
        energy, grad, hess = self.evaluate(channel, pos, quat)
        if not math.isfinite(energy):
            raise ContractError(f"step {step}: the potential is not finite at the state the step returned")
        row = {"step": step}

        # consistency with the reported contact force (translational inertia known to the verifier)
        x_hat = before["pos"] + h * before["lin_vel"] + h * h * self.scene.gravity
        inertia = (self.bodies.mass[:, None] * (pos - x_hat)) / (h * h)
        contact = grad[:, :3] - inertia
        error = np.linalg.norm(contact + after["contact_force"], axis=1)
        allowed = CONSISTENT * (self.force + np.linalg.norm(after["contact_force"], axis=1))
        if (error[dyn] > allowed[dyn]).any():
            i = int(np.flatnonzero(dyn & (error > allowed))[0])
            raise ContractError(f"step {step}: contact force of body {i} differs from minus the contact part of the "
                                f"potential gradient by {error[i]:.3g} N")

        # locality: no contact gradient on bodies far from everything
        gap, other = self.clearance(pos, quat)
        gap_before, _ = self.clearance(before["pos"], before["quat"])
        far = dyn & (gap > CLEARANCE) & (gap_before > CLEARANCE)  # lagged friction may act after a separation
        if far.any():
            leak = np.linalg.norm(contact[far], axis=1) / self.force[far]
            if (leak > 1e-6).any():
                i = int(np.flatnonzero(far)[int(np.argmax(leak))])
                raise ContractError(f"step {step}: body {i} is {gap[i] * 1e3:.2f} mm from everything but its "
                                    f"potential has a contact gradient of {leak.max():.3g} m|g|")

        # lift-off: contact energy of a body resting on the ground alone disappears when lifted
        if self.scene.ground:
            for i in np.flatnonzero(dyn & (other > LIFT_CLEARANCE)):
                rot = G.quat_to_matrix(quat[i])
                lowest = float(((self.bodies.samples[i] - self.bodies.com_local[i]) @ rot.T)[:, 2].min() + pos[i, 2])
                if lowest > 2e-3:
                    continue
                values = []
                for lift in (0.0, *LIFT):
                    p = pos.copy()
                    p[i, 2] += lift
                    e = energy if lift == 0.0 else self.evaluate(channel, p, quat)[0]
                    if not math.isfinite(e):
                        raise ContractError(f"step {step}: lifting body {i} by {lift * 1e3:.0f} mm gives a "
                                            f"non-finite potential")
                    values.append(e - 0.5 * self.bodies.mass[i] / (h * h) * float(np.sum((p[i] - x_hat[i]) ** 2)))
                tol = 1e-10 * max(abs(v) for v in values) + 1e-12 * self.force[i]
                if abs(values[1] - values[2]) > tol + 1e-9 * self.force[i]:
                    raise ContractError(f"step {step}: lifting body {i} from 5 to 10 mm above the ground changes its "
                                        f"non-inertial energy by {values[1] - values[2]:.3g} J")
                if values[0] < values[2] - tol - 1e-9 * self.force[i]:
                    raise ContractError(f"step {step}: body {i} has less energy in contact than lifted clear")
                row["lift_off_checked"] = row.get("lift_off_checked", 0) + 1

        # soft: stationarity, as the length of the Newton step at the returned state
        index = np.repeat(dyn, 6)
        row["gradient"] = float(self.scaled(grad).max(initial=0.0))
        a = 0.5 * (hess + hess.T)[np.ix_(index, index)]
        a = a + 1e-12 * max(np.trace(a) / max(len(a), 1), 1e-300) * np.eye(len(a))
        try:
            newton_step = -np.linalg.solve(a, grad.reshape(-1)[index]).reshape(-1, 6)
            row["stationarity"] = float(np.max(np.linalg.norm(newton_step[:, :3], axis=1)
                                               + np.linalg.norm(newton_step[:, 3:], axis=1) * self.bodies.radius[dyn]))
        except np.linalg.LinAlgError:
            row["stationarity"] = math.inf
        row["stationary"] = row["stationarity"] <= NEWTON_TOL

        # uncertainty report: the claimed distance to the minimiser against the measured one
        measured, found = self.minimiser_distance(channel, pos, quat, energy, grad, hess)
        claimed = float(np.asarray(after["solve_error"]).reshape(()))
        covered = measured <= UQ_SLACK * claimed + UQ_FLOOR
        sharp = claimed <= UQ_SHARP * measured + UQ_LOOSE
        row.update(claimed_converged=bool(np.asarray(after["converged"]).reshape(()) > 0.5), claimed_error=claimed,
                   minimiser_distance=measured, minimiser_found=found, covered=bool(covered), sharp=bool(sharp))
        # an unconverged verifier search gives a lower bound on the distance: it can still refute
        # coverage, but not sharpness
        row["uq"] = bool(covered and (sharp or not found))

        # soft: a perturbed state with a finite potential
        start = None
        for size in PERTURB:
            delta = np.zeros((self.n, 6))
            delta[dyn, :3] = self.rng.normal(size=(int(dyn.sum()), 3))
            delta[dyn, 3:] = self.rng.normal(size=(int(dyn.sum()), 3)) / self.bodies.radius[dyn, None]
            delta *= size / max(np.abs(delta[dyn]).max(), 1e-300)
            p, q = displace(pos, quat, delta, dyn)
            e, g, hh = self.evaluate(channel, p, q)
            if math.isfinite(e):
                start = (p, q, e, g, hh)
                break
        if start is None:
            row.update(derivatives=False, newton=False, note="no finite perturbed state")
            self.results.append(row)
            return row
        p0, q0, e0, g0, h0 = start

        # soft: energy differences against the Simpson integral of the gradient along a line
        ok = True
        worst = 0.0
        for _ in range(2):
            direction = np.zeros((self.n, 6))
            direction[dyn, :3] = self.rng.normal(size=(int(dyn.sum()), 3))
            direction[dyn, 3:] = self.rng.normal(size=(int(dyn.sum()), 3)) / self.bodies.radius[dyn, None]
            norm = math.sqrt(float(np.sum(direction[:, :3] ** 2)
                                   + np.sum((direction[:, 3:] * self.bodies.radius[:, None]) ** 2)))
            direction /= norm
            plus, g_plus, _ = self.evaluate(channel, *displace(p0, q0, FD_STEP * direction, dyn))
            minus, g_minus, _ = self.evaluate(channel, *displace(p0, q0, -FD_STEP * direction, dyn))
            if not (math.isfinite(plus) and math.isfinite(minus)):
                continue
            slopes = [float(np.sum(g * direction)) for g in (g_minus, g0, g_plus)]
            simpson = FD_STEP / 3.0 * (slopes[0] + 4.0 * slopes[1] + slopes[2])
            scale = 2.0 * FD_STEP * (abs(slopes[1]) + 1e-2 * float(self.force[dyn].max()))
            ratio = abs((plus - minus) - simpson) / (FD_TOL * scale)
            worst = max(worst, ratio)
            ok &= ratio <= 1.0
        row["derivative_error"] = worst
        row["derivatives"] = bool(ok)

        # soft: the verifier's own global Newton returns to the solver's state
        index = np.repeat(dyn, 6)
        symmetric = np.abs(h0 - h0.T).max(initial=0.0) <= 1e-8 * np.abs(h0).max(initial=1.0)
        sub = 0.5 * (h0 + h0.T)[np.ix_(index, index)]
        eig = np.linalg.eigvalsh(sub) if len(sub) else np.zeros(1)
        psd = eig.min() >= -1e-8 * max(abs(eig).max(), 1e-300)
        p, q, e, g, hh = p0, q0, e0, g0, h0
        converged = False
        for it in range(NEWTON_ITERATIONS):
            a = 0.5 * (hh + hh.T)[np.ix_(index, index)]
            a = a + 1e-12 * max(np.trace(a) / max(len(a), 1), 1e-300) * np.eye(len(a))
            try:
                step_vec = -np.linalg.solve(a, g.reshape(-1)[index])
            except np.linalg.LinAlgError:
                break
            delta = np.zeros(6 * self.n)
            delta[index] = step_vec
            delta = delta.reshape(self.n, 6)
            slope = float(g.reshape(-1)[index] @ step_vec)
            alpha, moved = 1.0, False
            for _ in range(30):
                pt, qt = displace(p, q, alpha * delta, dyn)
                et, gt, ht = self.evaluate(channel, pt, qt)
                if math.isfinite(et) and et <= e + 1e-4 * alpha * min(slope, 0.0) + 1e-14 * abs(e):
                    p, q, e, g, hh, moved = pt, qt, et, gt, ht, True
                    break
                alpha *= 0.5
            if distance(p[dyn], q[dyn], pos[dyn], quat[dyn], self.bodies.radius[dyn]) <= RETURN_TOL:
                converged = True
                break
            if not moved:
                break
        row["newton_iterations"] = it + 1
        row["newton_distance"] = distance(p[dyn], q[dyn], pos[dyn], quat[dyn], self.bodies.radius[dyn])
        row["hessian_symmetric"] = bool(symmetric)
        row["hessian_psd"] = bool(psd)
        row["newton"] = bool(converged and symmetric and psd)
        self.results.append(row)
        return row

    def minimiser_distance(self, channel, pos, quat, energy, grad, hess):
        """Scaled distance from the returned state to the minimiser of the step's potential, found with the
        verifier's own damped Newton iterations from that state; and whether they converged."""
        dyn = self.dyn
        index = np.repeat(dyn, 6)
        p, q, e, g, hh = pos, quat, energy, grad, hess
        for _ in range(MINIMISER_ITERATIONS):
            a = 0.5 * (hh + hh.T)[np.ix_(index, index)]
            a = a + 1e-12 * max(np.trace(a) / max(len(a), 1), 1e-300) * np.eye(len(a))
            try:
                step_vec = -np.linalg.solve(a, g.reshape(-1)[index])
            except np.linalg.LinAlgError:
                break
            delta = np.zeros(6 * self.n)
            delta[index] = step_vec
            delta = delta.reshape(self.n, 6)
            length = float(np.max(np.linalg.norm(delta[dyn, :3], axis=1)
                                  + np.linalg.norm(delta[dyn, 3:], axis=1) * self.bodies.radius[dyn], initial=0.0))
            if length <= MINIMISER_TOL:
                return distance(p[dyn], q[dyn], pos[dyn], quat[dyn], self.bodies.radius[dyn]), True
            slope = float(g.reshape(-1)[index] @ step_vec)
            alpha, moved = 1.0, False
            for _ in range(30):
                pt, qt = displace(p, q, alpha * delta, dyn)
                et, gt, ht = self.evaluate(channel, pt, qt)
                if math.isfinite(et) and et <= e + 1e-4 * alpha * min(slope, 0.0) + 1e-14 * abs(e):
                    p, q, e, g, hh, moved = pt, qt, et, gt, ht, True
                    break
                alpha *= 0.5
            if not moved:
                break
        return distance(p[dyn], q[dyn], pos[dyn], quat[dyn], self.bodies.radius[dyn]), False

    def uq(self):
        """Fraction of probes whose solve_error was confirmed (1 if nothing was probed)."""
        checks = [float(r["uq"]) for r in self.results if "uq" in r]
        return float(np.mean(checks)) if checks else 1.0

    def finish(self, channel, after):
        """The probes must not have changed the solver's state."""
        now = channel.state()
        for key, value in after.items():
            if key in now and not np.array_equal(np.asarray(now[key], dtype=np.float64), value):
                raise ContractError(f"potential() changed the solver state ({key})")

    def factor(self):
        """Fraction of soft checks passed over all probes (1 if nothing was probed)."""
        checks = [float(r.get(k, False)) for r in self.results for k in ("stationary", "newton")]
        return float(np.mean(checks)) if checks else 1.0
