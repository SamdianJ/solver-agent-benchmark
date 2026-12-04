"""S06 holdout: scene families drawn from a seed, each with the physical expectations it is scored on.

Each family targets a known way rigid-body contact solvers fail.
A family returns (scene dict, mesh files {name: obj text}, expectations); expectations are the
analytic or kinematic facts the trajectory must satisfy and never leave the verifier.

Expectation keys (all optional; see rules.py):
  rest_after   s          every dynamic body comes to rest after this time
  settle       {id: [z]}  final centre-of-mass height must be one of these (resting on a face)
  stick        [id, t]    the body must not move after t (static friction)
  line         [id, a(3), until]  uniform acceleration a until a time, after the contact transient
  free_spin    [ids]      torque-free bodies: world angular momentum conserved and the orientation
                          matches the exactly integrated rigid rotation
  side         [id, point(3), normal(3)]  the centre must stay on the positive side (no tunnelling)
  order        until      rerun at dt/2 and dt/4: the paths (centre and orientation) up to this time converge at
                          first order. Only for smooth motion: a block set down on a face starts with a
                          contact transient faster than the step, whose numerical damping depends on dt
  determinism  True       rerun once: the trajectory must be the same
"""
import math
import random

import numpy as np

import meshgen as M
from scene import prism_mesh

G_VEC = [0.0, 0.0, -9.81]


def quat(axis, angle):
    a = np.asarray(axis, dtype=float)
    a = a / np.linalg.norm(a)
    s = math.sin(angle / 2)
    return [float(a[0] * s), float(a[1] * s), float(a[2] * s), float(math.cos(angle / 2))]


def quat_mul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return [aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz]


def rotate(q, v):
    x, y, z, w = q
    u = np.array([x, y, z])
    v = np.asarray(v, dtype=float)
    t = 2 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def box(hx, hy, hz):
    return {"kind": "box", "half_extents": [hx, hy, hz]}


def body(id_, shape, pos, density=800.0, q=None, v=None, w=None, static=False):
    out = {"id": id_, "shape": shape, "density": density, "pos": [float(c) for c in pos]}
    if q is not None:
        out["quat"] = [float(c) for c in q]
    if v is not None:
        out["lin_vel"] = [float(c) for c in v]
    if w is not None:
        out["ang_vel"] = [float(c) for c in w]
    if static:
        out["static"] = True
    return out


def scene(bodies, dt, duration, mu, ground=True, gravity=G_VEC):
    return {"gravity": list(gravity), "dt": dt, "duration": duration, "mu": mu, "ground": ground, "bodies": bodies}


# ------------------------------------------------------------------ families

def f1_stack(rng):
    """Boxes dropped onto each other with yaw offsets: edge mid-planes, guard or line-search stalls."""
    count = rng.randint(2, 4)
    bodies, top, rest, settle = [], 0.0, 0.0, {}  # top of the tower as placed; as it will rest
    dt = rng.choice([1 / 120, 1 / 100, 1 / 60])
    for k in range(count):
        h = rng.uniform(0.03, 0.055)
        hz = rng.uniform(0.6, 1.0) * h
        gap = 0.0 if k == 0 else rng.uniform(0.001, 0.03)
        yaw = rng.uniform(10, 35) * (1 if k % 2 else -1)
        bodies.append(body(f"box{k}", box(h, h * rng.uniform(0.8, 1.0), hz), [rng.uniform(-0.004, 0.004),
                      rng.uniform(-0.004, 0.004), top + gap + hz], density=rng.uniform(400, 1200),
                      q=quat([0, 0, 1], math.radians(yaw))))
        settle[f"box{k}"] = [rest + hz]
        top += gap + 2 * hz
        rest += 2 * hz
    return scene(bodies, dt, 2.0, rng.uniform(0.3, 0.8)), {}, {"rest_after": 1.5, "settle": settle, "determinism": True}


def f2_landing(rng):
    """A tilted box or prism landing on a corner or an edge: corner sampling, impact convergence."""
    if rng.random() < 0.5:
        hx, hy, hz = rng.uniform(0.04, 0.09), rng.uniform(0.03, 0.07), rng.uniform(0.02, 0.05)
        shape, rest = box(hx, hy, hz), [hx, hy, hz]
    else:
        n, r, hh = rng.randint(3, 6), rng.uniform(0.04, 0.08), rng.uniform(0.02, 0.05)
        shape = {"kind": "prism", "sides": n, "radius": r, "half_height": hh}
        rest = [hh, r * math.cos(math.pi / n)]  # on a cap, or on a side face
    axis = [rng.uniform(-1, 1), rng.uniform(-1, 1), 0.0]
    q = quat(axis, math.radians(rng.uniform(20, 50)))
    z = rng.uniform(0.15, 0.4)
    b = body("lander", shape, [0, 0, z], density=rng.uniform(500, 1500), q=q,
             v=[rng.uniform(-0.3, 0.3), rng.uniform(-0.3, 0.3), -rng.uniform(0.5, 2.0)],
             w=[rng.uniform(-2, 2) for _ in range(3)])
    return (scene([b], rng.choice([1 / 120, 1 / 240]), 1.6, rng.uniform(0.4, 0.8)), {},
            {"rest_after": 1.3, "settle": {"lander": rest}})


def f3_table(rng):
    """Flat-bottomed bodies settling on a static table: rocking from lost corners or contact switching."""
    th = rng.uniform(0.02, 0.05)
    table = body("table", box(0.35, 0.35, th), [0, 0, th], static=True)
    bodies, settle = [table], {}
    top = 2 * th
    for k in range(rng.randint(1, 3)):
        hx, hy, hz = rng.uniform(0.03, 0.08), rng.uniform(0.02, 0.06), rng.uniform(0.015, 0.04)
        x, y = -0.2 + 0.2 * k, rng.uniform(-0.15, 0.15)  # one per 0.2 m cell along x: no initial overlap
        bodies.append(body(f"slab{k}", box(hx, hy, hz), [x, y, top + hz + rng.uniform(0.0005, 0.003)],
                           density=rng.uniform(300, 2000), q=quat([0, 0, 1], rng.uniform(0, math.pi))))
        settle[f"slab{k}"] = [top + hz]
    return (scene(bodies, rng.choice([1 / 60, 1 / 120, 1 / 240]), 1.5, rng.uniform(0.3, 0.9)), {},
            {"rest_after": 1.0, "settle": settle})


def f4_mesh_terrain(rng):
    """Non-convex meshes dropped onto a static mesh terrain: mesh SDF accuracy and smoothness."""
    meshes, bodies = {}, []
    if rng.random() < 0.5:
        v, f = M.groove()
        meshes["terrain.obj"] = M.to_obj(v, f, "groove")
    else:
        v, f = M.steps(count=rng.randint(2, 4))
        meshes["terrain.obj"] = M.to_obj(v, f, "steps")
    bodies.append(body("terrain", {"kind": "mesh", "file": "terrain.obj"}, [0, 0, 0], static=True))
    makers = [("lbracket", M.lbracket), ("tee", M.tee), ("cross", M.cross_shape)]
    floor = float(np.asarray(v)[:, 2].max())  # parts start above the terrain and above each other
    for k in range(rng.randint(1, 2)):
        name, make = rng.choice(makers)
        mv, mf = make(rng.uniform(0.7, 1.2))
        meshes[f"part{k}.obj"] = M.to_obj(mv, mf, name)
        q = quat([rng.random(), rng.random(), rng.random()], rng.uniform(0, math.pi))
        z = np.array([rotate(q, p)[2] for p in mv])
        lift = floor + rng.uniform(0.02, 0.05) - z.min()
        bodies.append(body(f"part{k}", {"kind": "mesh", "file": f"part{k}.obj"},
                           [rng.uniform(-0.12, 0.12), rng.uniform(-0.12, 0.12), lift],
                           density=rng.uniform(300, 1500), q=q))
        floor = lift + z.max()
    return scene(bodies, 1 / 120, 2.0, rng.uniform(0.4, 0.8)), meshes, {"rest_after": 1.6, "determinism": True}


def _incline(rng, angle):
    ramp = body("ramp", box(0.6, 0.3, 0.05), [0, 0, 0], q=quat([0, 1, 0], angle), static=True)
    normal = rotate(ramp["quat"], [0, 0, 1])
    down = rotate(ramp["quat"], [1, 0, 0])
    return ramp, np.asarray(normal), np.asarray(down)


def f5_roll(rng):
    """A ball or a capsule rolling down a ramp without slipping: friction at a moving contact,
    curved-versus-flat contact forces, rotational inertia."""
    angle = math.radians(rng.uniform(8, 20))
    ramp, normal, down = _incline(rng, angle)
    if rng.random() < 0.5:
        r = rng.uniform(0.03, 0.08)
        shape, k_inertia, q = {"kind": "ball", "radius": r}, 0.4, None
    else:
        r, hh = rng.uniform(0.025, 0.05), rng.uniform(0.03, 0.08)
        shape = {"kind": "capsule", "radius": r, "half_height": hh}
        # axis horizontal and across the slope (along world y): rolls about its own axis
        q = quat([1, 0, 0], math.pi / 2)
        mc, mh = math.pi * r * r * 2 * hh, 2 / 3 * math.pi * r ** 3  # per unit density
        k_inertia = (mc * 0.5 + 2 * mh * 0.4) / (mc + 2 * mh)  # I_axis / (m r^2)
    mu = rng.uniform(0.4, 0.8)
    start = -0.45 * down + (0.05 + r + 1e-5) * normal  # on the ramp: the line expectation starts at t = 0
    b = body("roller", shape, start, density=rng.uniform(400, 1500), q=q)
    accel = 9.81 * math.sin(angle) / (1 + k_inertia)
    a_vec = (accel * down).tolist()
    duration = 0.8
    return (scene([ramp, b], rng.choice([1 / 120, 1 / 240]), duration, mu, ground=False), {},
            {"line": ["roller", a_vec, duration], "order": duration})


def f6_friction(rng, stick):
    """A block on an incline below (stick) or above the friction angle: static friction without
    creep, or the kinetic deceleration g (sin - mu cos)."""
    mu = rng.uniform(0.3, 0.7)
    friction_angle = math.atan(mu)
    angle = friction_angle * (rng.uniform(0.4, 0.85) if stick else rng.uniform(1.2, 1.6))
    angle = min(angle, math.radians(40))
    ramp, normal, down = _incline(rng, angle)
    h = rng.uniform(0.03, 0.06)
    hz = h * rng.uniform(0.5, 1.0)
    b = body("block", box(h, h * rng.uniform(0.7, 1.0), hz), -0.3 * down + (0.05 + hz + 1e-5) * normal,
             density=rng.uniform(300, 2000), q=ramp["quat"])
    sc = scene([ramp, b], rng.choice([1 / 60, 1 / 120, 1 / 240]), 1.2, mu, ground=False)
    if stick:
        return sc, {}, {"stick": ["block", 0.3]}
    accel = 9.81 * (math.sin(angle) - mu * math.cos(angle))
    return sc, {}, {"line": ["block", (accel * down).tolist(), 0.8]}


def f7_spin(rng):
    """Torque-free tumbling of an asymmetric body (box, prism or off-centre mesh): rotation update,
    world versus body angular velocity, inertia tensor with products of inertia."""
    kind = rng.choice(["box", "prism", "mesh"])
    meshes = {}
    if kind == "box":
        shape = box(rng.uniform(0.04, 0.15), rng.uniform(0.03, 0.1), rng.uniform(0.01, 0.05))
    elif kind == "prism":
        shape = {"kind": "prism", "sides": rng.randint(3, 6), "radius": rng.uniform(0.04, 0.1),
                 "half_height": rng.uniform(0.01, 0.06)}
    else:
        name, make = rng.choice([("lbracket", M.lbracket), ("tee", M.tee)])
        mv, mf = make(rng.uniform(0.7, 1.3))
        meshes["spinner.obj"] = M.to_obj(mv, mf, name)
        shape = {"kind": "mesh", "file": "spinner.obj"}
    w = [rng.uniform(-6, 6) for _ in range(3)]
    gravity = G_VEC if rng.random() < 0.5 else [0.0, 0.0, 0.0]
    b = body("spinner", shape, [0, 0, 2.0], density=rng.uniform(300, 1500),
             q=quat([rng.random() - 0.5, rng.random() - 0.5, rng.random()], rng.uniform(0, math.pi)),
             v=[rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(0, 2)], w=w)
    duration = 0.6 if gravity[2] else 2.0  # in free fall it must not reach the (absent) ground anyway
    expect = {"free_spin": ["spinner"], "line": ["spinner", gravity, duration], "order": duration}
    return scene([b], rng.choice([1 / 60, 1 / 120]), duration, 0.5, ground=False, gravity=gravity), meshes, expect


def f8_impact(rng):
    """A fast ball against a thin static plate: tunnelling through the plate in one step."""
    thickness = rng.uniform(0.004, 0.012)
    plate = body("plate", box(0.3, 0.3, thickness / 2), [0, 0, 0.3], static=True)
    r = rng.uniform(0.01, 0.03)
    speed = rng.uniform(3.0, 8.0)
    b = body("bullet", {"kind": "ball", "radius": r}, [rng.uniform(-0.05, 0.05), rng.uniform(-0.05, 0.05),
                                                     0.3 + thickness / 2 + r + 0.02],
             density=rng.uniform(1000, 8000), v=[rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5), -speed])
    sc = scene([plate, b], rng.choice([1 / 60, 1 / 120]), 0.5, rng.uniform(0.2, 0.6), ground=True)
    return sc, {}, {"side": ["bullet", [0, 0, 0.3], [0, 0, 1]]}


def f9_far(rng):
    """A block sliding slowly down a static slab 1-5 km from the origin, just above its friction
    angle. Its first steps move it by h^2 a ~ 1e-5 m, far below the float32 spacing there (0.6-5e-4 m):
    a solver that stores positions in float32 never gets it moving."""
    offset = np.array([rng.uniform(1000, 5000) * rng.choice([-1, 1]), rng.uniform(1000, 5000) * rng.choice([-1, 1]), 0])
    mu = rng.uniform(0.4, 0.7)
    angle = math.atan(mu) + math.radians(rng.uniform(0.5, 1.5))
    slab = body("slab", box(0.4, 0.3, 0.05), offset.tolist(), q=quat([0, 1, 0], angle), static=True)
    normal = np.asarray(rotate(slab["quat"], [0, 0, 1]))
    down = np.asarray(rotate(slab["quat"], [1, 0, 0]))
    h = rng.uniform(0.03, 0.06)
    b = body("block", box(h, h, h), (offset - 0.25 * down + (0.05 + h + 1e-5) * normal).tolist(), density=800,
             q=slab["quat"])
    accel = 9.81 * (math.sin(angle) - mu * math.cos(angle))
    return (scene([slab, b], 1 / 120, 1.2, mu, ground=False), {},
            {"line": ["block", (accel * down).tolist(), 1.2]})


# ------------------------------------------------------------------ corner families
# Scenes at the edges of the operating envelope stated in the instructions (time step, friction
# coefficient, speed, duration, mass ratio, smallest feature, distance from the origin). A solver
# that only works in the middle of the envelope fails them; their mean is the "corner" subscore.

def _stack_at(rng, count, gap, dt, duration, rest_after):
    """Yawed boxes stacked on the ground with a gap below each; settle heights of the resting tower."""
    bodies, top, rest, settle = [], 0.0, 0.0, {}
    for k in range(count):
        h = rng.uniform(0.035, 0.055)
        hz = rng.uniform(0.5, 0.8) * h
        g = gap(k)
        bodies.append(body(f"box{k}", box(h, h * rng.uniform(0.75, 1.0), hz),
                           [rng.uniform(-0.003, 0.003), rng.uniform(-0.003, 0.003), top + g + hz],
                           density=rng.uniform(400, 1500), q=quat([0, 0, 1], math.radians(rng.uniform(-30, 30)))))
        settle[f"box{k}"] = [rest + hz]
        top += g + 2 * hz
        rest += 2 * hz
    return scene(bodies, dt, duration, rng.uniform(0.4, 0.8)), settle


def c_small_dt_rest(rng):
    """A tower set down at rest and left for 4-6 s at dt = 1/240: it must come to rest and stay there.

    The check starts at 2 s: a compliant contact set down within its range settles first, and backward
    Euler damps that slowly at a small step (the reference: 2 mm/s at 0.5 s, 0.4 mm/s at 1 s, none by
    2 s). What fails is motion that never decays, such as a limit cycle of the contact set.
    """
    count = rng.randint(2, 3)
    sc, settle = _stack_at(rng, count, lambda k: 1e-5, 1 / 240, rng.choice([4.0, 5.0, 6.0]), 2.0)
    return sc, {}, {"rest_after": 2.0, "settle": settle, "stick": [f"box{count - 1}", 2.0]}


def c_coarse_dt(rng):
    """A tower dropped at the coarsest step, dt = 1/30."""
    sc, settle = _stack_at(rng, rng.randint(2, 4), lambda k: rng.uniform(0.005, 0.02) if k else 0.0, 1 / 30, 2.0, 1.5)
    return sc, {}, {"rest_after": 1.5, "settle": settle}


def c_frictionless_edge(rng):
    """A block sliding down a frictionless ramp (mu = 0) and off its lower end: uniform acceleration
    g sin(angle) on the ramp, and the convex edge must not add energy."""
    angle = math.radians(rng.uniform(12, 30))
    ramp, normal, down = _incline(rng, angle)
    h = rng.uniform(0.025, 0.05)
    hz = h * rng.uniform(0.5, 1.0)
    start = rng.uniform(0.2, 0.4)
    b = body("block", box(h, h * rng.uniform(0.7, 1.0), hz), (-start * down + (0.05 + hz + 1e-5) * normal).tolist(),
             density=rng.uniform(300, 2000), q=ramp["quat"])
    accel = 9.81 * math.sin(angle)
    t_edge = math.sqrt(2 * (start + 0.6 - h) / accel)  # the front face reaches the end of the ramp
    return (scene([ramp, b], rng.choice([1 / 120, 1 / 240]), round(t_edge + 0.4, 3), 0.0, ground=False), {},
            {"line": ["block", (accel * down).tolist(), round(0.9 * t_edge, 3)]})


def c_fast_roll(rng):
    """A ball rolling down a long ramp at dt = 1/60 until each step moves it by more than its diameter
    (2.2 radii, so it turns by 2.2 rad per step)."""
    angle = math.radians(rng.uniform(20, 30))
    ramp = body("ramp", box(1.6, 0.3, 0.05), [0, 0, 0], q=quat([0, 1, 0], angle), static=True)
    normal, down = np.asarray(rotate(ramp["quat"], [0, 0, 1])), np.asarray(rotate(ramp["quat"], [1, 0, 0]))
    r = rng.uniform(0.015, 0.025)
    accel = 9.81 * math.sin(angle) / 1.4
    duration = round(1.1 * 120 * r / accel, 3)  # final speed: 2.2 radii per step of 1/60 s
    assert accel * duration ** 2 / 2 < 2.9, "the ball would leave the ramp"
    b = body("ball", {"kind": "ball", "radius": r}, (-1.5 * down + (0.05 + r + 1e-5) * normal).tolist(),
             density=rng.uniform(500, 3000))
    return (scene([ramp, b], 1 / 60, duration, rng.uniform(0.5, 1.0), ground=False), {},
            {"line": ["ball", (accel * down).tolist(), duration]})


def c_bullet(rng):
    """A small ball at 20-30 m/s against a 3-5 mm static plate, at dt = 1/60 or 1/30."""
    thickness = rng.uniform(0.003, 0.005)
    plate = body("plate", box(0.3, 0.3, thickness / 2), [0, 0, 0.3], static=True)
    r = rng.uniform(0.006, 0.012)
    b = body("bullet", {"kind": "ball", "radius": r}, [rng.uniform(-0.03, 0.03), rng.uniform(-0.03, 0.03),
                                                     0.3 + thickness / 2 + r + rng.uniform(0.03, 0.06)],
             density=rng.uniform(2000, 8000), v=[rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5), -rng.uniform(20, 30)])
    return (scene([plate, b], rng.choice([1 / 60, 1 / 30]), 0.3, rng.uniform(0.2, 0.6)), {},
            {"side": ["bullet", [0, 0, 0.3], [0, 0, 1]]})


def c_heavy_thin(rng):
    """A heavy box landing on a light 3 mm plate on the ground (mass ratio several hundred)."""
    t = 0.0015
    plate = body("plate", box(rng.uniform(0.12, 0.15), rng.uniform(0.12, 0.15), t), [0, 0, t],
                 density=rng.uniform(100, 200))
    h = rng.uniform(0.04, 0.05)
    heavy = body("heavy", box(h, h, h), [rng.uniform(-0.02, 0.02), rng.uniform(-0.02, 0.02),
                                         2 * t + rng.uniform(0.01, 0.03) + h],
                 density=rng.uniform(10000, 20000), q=quat([0, 0, 1], math.radians(rng.uniform(0, 45))))
    return (scene([plate, heavy], 1 / 120, 1.5, rng.uniform(0.3, 0.7)), {},
            {"rest_after": 1.0, "settle": {"plate": [t], "heavy": [2 * t + h]}})


CORNER = {"far", "rest240", "coarse30", "edge0", "fastroll", "bullet", "heavythin"}

FAMILIES = [("stack", f1_stack), ("landing", f2_landing), ("landing", f2_landing), ("table", f3_table),
            ("terrain", f4_mesh_terrain), ("roll", f5_roll),
            # one of each: sliding exposes errors in the kinetic friction force, sticking exposes creep
            ("stick", lambda rng: f6_friction(rng, stick=True)), ("slide", lambda rng: f6_friction(rng, stick=False)),
            ("spin", f7_spin), ("spin", f7_spin), ("impact", f8_impact), ("far", f9_far),
            # corner families last, so the scenes above stay the same for every seed
            ("rest240", c_small_dt_rest), ("coarse30", c_coarse_dt), ("edge0", c_frictionless_edge),
            ("fastroll", c_fast_roll), ("bullet", c_bullet), ("heavythin", c_heavy_thin)]


def holdout(seed):
    """List of (name, scene dict, meshes, expectations) for a seed."""
    rng = random.Random(seed)
    out = []
    for k, (family, make) in enumerate(FAMILIES):
        sc, meshes, expect = make(rng)
        out.append((f"{k:02d}-{family}", sc, meshes, expect))
    return out
