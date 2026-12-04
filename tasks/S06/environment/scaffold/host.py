"""Host one scene for a recorder in another process: build the solver, step and evaluate on request.

Usage: python -I host.py <scene.json> <solver_dir> <command_fd> <state_fd>

Commands are single bytes on the command pipe; every answer is one frame on the state pipe (an
8-byte little-endian length, then an uncompressed .npz):

- after the solver is built, and after "s" (one step): the arrays of Solver.state();
- "t": Solver.state() again, without stepping;
- "p" followed by a frame with "pos" and "quat": Solver.potential(pos, quat) as "energy", "grad", "hess";
- "q" or end of input: exit.
"""
import io
import os
import struct
import sys
from pathlib import Path

import numpy as np

SAVEZ = np.savez  # bound before any submitted code is imported
LOAD = np.load


def send(fd, arrays):
    buffer = io.BytesIO()
    SAVEZ(buffer, **{key: np.asarray(value) for key, value in arrays.items()})
    data = buffer.getvalue()
    os.write(fd, struct.pack("<Q", len(data)))
    view = memoryview(data)
    while view:
        view = view[os.write(fd, view):]


def receive(fd):
    def exact(n):
        chunks = []
        while n:
            chunk = os.read(fd, n)
            if not chunk:
                raise EOFError
            chunks.append(chunk)
            n -= len(chunk)
        return b"".join(chunks)

    (size,) = struct.unpack("<Q", exact(8))
    with LOAD(io.BytesIO(exact(size)), allow_pickle=False) as frame:
        return {key: np.array(frame[key]) for key in frame.files}


def main():
    scene_path, solver_dir = Path(sys.argv[1]), Path(sys.argv[2])
    command_fd, state_fd = int(sys.argv[3]), int(sys.argv[4])
    sys.path[:0] = [str(Path(__file__).parent), str(solver_dir)]
    from scene import load_scene  # noqa: PLC0415

    scene = load_scene(scene_path)
    from solver import Solver  # noqa: PLC0415

    solver = Solver(scene, "cuda:0")
    send(state_fd, solver.state())
    while True:
        command = os.read(command_fd, 1)
        if command == b"s":
            solver.step(scene.dt)
            send(state_fd, solver.state())
        elif command == b"t":
            send(state_fd, solver.state())
        elif command == b"p":
            query = receive(command_fd)
            energy, grad, hess = solver.potential(query["pos"], query["quat"])
            send(state_fd, {"energy": np.asarray(energy, dtype=np.float64), "grad": grad, "hess": hess})
        else:
            break


if __name__ == "__main__":
    main()
