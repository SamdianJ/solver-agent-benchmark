"""Replay S06 scenes with a solver directory in this process and score them like the verifier.

    python scripts/verify-s06-local.py --solver <solver dir> --out runs/s06/<name> [--seed N] [scenes...]

Same scene list, probe schedule, variational checks and rules as tests/grade.py, but without the
process isolation, the source scan and the time limits (wall times are reported instead).
"""
import argparse
import dataclasses
import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TASK = ROOT / "tasks/S06"
sys.path[:0] = [str(TASK / "tests"), str(TASK / "environment/scaffold")]
from grade import PROBE_FRACTIONS, STATE_KEYS  # noqa: E402
import families  # noqa: E402
from rules import (EXPECT, SCALES, Bodies, aggregate, measure, quality, refinement_order,  # noqa: E402
                   refinement_quality, rerun_difference, scene_score)
from scene import load_scene  # noqa: E402
from variational import ContractError, Probe  # noqa: E402


class LocalChannel:
    def __init__(self, solver):
        self.solver = solver

    def potential(self, pos, quat):
        return self.solver.potential(np.array(pos), np.array(quat))

    def state(self):
        return {k: np.asarray(v, dtype=np.float64) for k, v in self.solver.state().items()}


def write_holdout(seed, root):
    """Write the seed's holdout scenes (one folder each, with its meshes); return [(path, expect)]."""
    out = []
    for name, data, meshes, expect in families.holdout(seed):
        folder = root / name
        (folder / "meshes").mkdir(parents=True)
        for file, text in meshes.items():
            (folder / "meshes" / file).write_text(text)
        (folder / f"{name}.json").write_text(json.dumps(data))
        out.append((folder / f"{name}.json", expect))
    return out


def run(path, solver_cls, probes=True, factor=1):
    """Replay one scene (time step divided by ``factor``); probes only when ``probes``."""
    scene = load_scene(path)
    if factor != 1:
        scene = dataclasses.replace(scene, dt=scene.dt / factor)
    bodies = Bodies(scene)
    probe = Probe(scene, bodies, np.random.default_rng(zlib.crc32(scene.name.encode())))
    planned = {max(1, round(f * scene.steps)) for f in PROBE_FRACTIONS}
    weight = bodies.mass * max(float(np.linalg.norm(scene.gravity)), 1.0)
    start = time.perf_counter()
    solver = solver_cls(scene, "cuda:0")
    channel = LocalChannel(solver)
    frames = [channel.state()]
    impact_probed = False
    probe_time = 0.0
    for k in range(1, scene.steps + 1):
        solver.step(scene.dt)
        frames.append(channel.state())
        force = np.linalg.norm(frames[-1]["contact_force"], axis=1)
        impact = not impact_probed and bool((force[~bodies.static] > 3 * weight[~bodies.static]).any())
        if probes and (k in planned or impact):
            impact_probed |= impact
            began = time.perf_counter()
            probe.probe(channel, k, frames[-2], frames[-1], scene.dt)
            probe.finish(channel, frames[-1])
            probe_time += time.perf_counter() - began
    wall = time.perf_counter() - start
    trace = {key: np.stack([f[key] for f in frames]) for key in STATE_KEYS}
    trace["t"] = scene.dt * np.arange(len(frames))
    return scene, trace, probe, wall - probe_time, probe_time


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--solver", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261203)
    parser.add_argument("--only", nargs="*", help="run only scenes whose name contains one of these")
    parser.add_argument("--holdout-only", action="store_true")
    parser.add_argument("scenes", nargs="*", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.solver.resolve()))
    from solver import Solver  # noqa: PLC0415

    args.out.mkdir(parents=True, exist_ok=True)
    if args.scenes:
        # an explicit scene may carry its expectations in <scene>.expect.json next to it
        jobs = [(p, json.loads(p.with_suffix(".expect.json").read_text()) if p.with_suffix(".expect.json").exists()
                 else None, "public") for p in args.scenes]
    else:
        jobs = [] if args.holdout_only else [(p, None, "public") for p in
                                             sorted((TASK / "environment/scaffold/scenes/public").glob("*.json"))]
        jobs += [(p, e, "holdout") for p, e in write_holdout(args.seed, args.out / f"holdout-{args.seed}")]
    if args.only:
        jobs = [job for job in jobs if any(o in job[0].stem for o in args.only)]
    rows = []
    for path, expect, partition in jobs:
        try:
            scene, trace, probe, wall, probe_wall = run(path, Solver)
            np.savez_compressed(args.out / f"{scene.name}.npz", **trace)
            row = measure(trace, scene, expect)
            row["variational"] = probe.factor()
            row["probes"] = probe.results
            row["rules"]["uq"] = probe.uq()
            spec = EXPECT.get(scene.name, {}) if expect is None else expect
            bodies = Bodies(scene)
            if spec.get("determinism"):
                row["rerun_m"] = rerun_difference(trace, run(path, Solver, probes=False)[1], bodies)
                row["rules"]["determinism"] = quality(row["rerun_m"], SCALES["determinism_m"])
            if "order" in spec:
                levels = [trace] + [run(path, Solver, probes=False, factor=f)[1] for f in (2, 4)]
                row["order"], row["order_e1_m"], row["order_e2_m"] = refinement_order(levels, scene, bodies, spec["order"])
                row["rules"]["order"] = refinement_quality(row["order"])
            row["score"] = scene_score(row) * row["variational"]
            row.update(wall_s=round(wall, 1), probe_s=round(probe_wall, 1))
        except (ValueError, ContractError) as error:
            row = {"id": Path(path).stem, "score": 0.0, "failure": str(error)}
        row["partition"] = partition
        rows.append(row)
        brief = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items() if k not in ("rules", "probes")}
        print(json.dumps(brief), flush=True)
        if "probes" in row:
            for p in row["probes"]:
                print("   probe", {k: (round(v, 6) if isinstance(v, float) else v) for k, v in p.items()}, flush=True)
    reward, groups = aggregate(rows)
    corner = [v for k, v in groups.items() if k in families.CORNER]
    print(json.dumps({"reward": round(reward, 6), "corner": round(sum(corner) / len(corner), 4) if corner else None,
                      "families": {k: round(v, 4) for k, v in groups.items()}}), flush=True)
    (args.out / "score.json").write_text(json.dumps(rows, indent=1, default=float) + "\n")


if __name__ == "__main__":
    main()
