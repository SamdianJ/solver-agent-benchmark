"""Run the solver in /work/solver on scene files and save the trajectories.

    python /opt/s06/run_public.py --out /tmp/public                 # the public scenes
    python /opt/s06/run_public.py --out /tmp/mine my_scene.json     # your own scene files

Each scene is written to <out>/<scene>.npz with the arrays "t" and, per frame (the state before
the first step, then after every step), the arrays returned by Solver.state(). Nothing is scored
here; the verifier replays its own scenes with the same driver protocol.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
KEYS = ("pos", "quat", "lin_vel", "ang_vel", "contact_force", "contact_torque", "pair_force", "converged",
        "solve_error")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--solver", type=Path, default=Path("/work/solver"))
    parser.add_argument("scenes", nargs="*", type=Path)
    args = parser.parse_args()
    sys.path[:0] = [str(HERE), str(args.solver)]
    from scene import load_scene  # noqa: PLC0415
    from solver import Solver  # noqa: PLC0415

    paths = args.scenes or sorted((HERE / "scenes/public").glob("*.json"))
    args.out.mkdir(parents=True, exist_ok=True)
    for path in paths:
        scene = load_scene(path)
        start = time.perf_counter()
        solver = Solver(scene, "cuda:0")
        frames = [solver.state()]
        for _ in range(scene.steps):
            solver.step(scene.dt)
            frames.append(solver.state())
        trace = {key: np.stack([np.asarray(f[key], dtype=np.float64) for f in frames]) for key in KEYS}
        trace["t"] = scene.dt * np.arange(scene.steps + 1)
        np.savez_compressed(args.out / f"{scene.name}.npz", **trace)
        print(f"{scene.name}: {scene.steps} steps of {scene.dt:.5f} s in {time.perf_counter() - start:.1f} s wall",
              flush=True)


if __name__ == "__main__":
    main()
