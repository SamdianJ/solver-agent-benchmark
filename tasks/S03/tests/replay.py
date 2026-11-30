"""Replay instrumentation. The parent computes expectations without loading stepper."""
import json
from pathlib import Path
import sys

import numpy as np


def initial(model, case):
    def buffer(values):
        if not case["strided"]:
            return np.array(values, dtype=float)
        storage = np.full(2 * len(values), 17.0)
        storage[::2] = values
        return storage[::2]

    return model.State(buffer(case["q"]), buffer(case["v"]), buffer([case["slip"]]), case["time"])


def observe(state):
    return [*state.q, *state.v, state.slip[0], float(state.time)]


def schedule(case):
    dt = case["dt"]
    for i in range(40):
        if i == case["prefix"]:
            for multiple in case["reject_multiples"]:
                yield dt * multiple, False
        yield dt, True


def run(case):
    import model
    from stepper import attempt

    contact = model.Contact(**case["contact"])
    state = initial(model, case)
    buffers = (state.q, state.v, state.slip)
    rows = []
    for dt, _ in schedule(case):
        calls = []
        decision = None

        def checked(trial_state, step):
            nonlocal decision
            calls.append(float(step))
            decision = model.advance(trial_state, step, contact)
            return decision

        accepted = attempt(state, dt, checked)
        bound = all(a is b for a, b in zip(buffers, (state.q, state.v, state.slip)))
        guards = all(a.base is None or np.all(a.base[1::2] == 17.0) for a in buffers)
        matches = isinstance(accepted, (bool, np.bool_)) and accepted == decision
        valid = matches and bound and guards and calls == [dt]
        rows.append({"state": observe(state), "accepted": bool(accepted), "valid": bool(valid)})
    return rows


if __name__ == "__main__":
    case = json.loads(sys.stdin.read())
    Path(sys.argv[1]).write_text(json.dumps(run(case), allow_nan=False))
