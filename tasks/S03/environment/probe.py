"""Public reproduction: compare reject/retry with the same accepted physical steps."""
from functools import partial

import numpy as np

from model import Contact, State, advance
from stepper import attempt


def replay(reject_first):
    state = State(np.array([0.025, -0.0049]), np.array([0.08, -0.14]), np.array([0.00032]), 0.2)
    trial = partial(advance, contact=Contact())
    if reject_first:
        assert not attempt(state, 0.015, trial)
        print("after rejection:", state.q, state.v, state.slip, state.time)
    initial_vx = state.v[0]
    for _ in range(8):
        assert attempt(state, 0.001, trial)
    return state, Contact().mass * (state.v[0] - initial_vx)


if __name__ == "__main__":
    clean, impulse = replay(False)
    retry, retry_impulse = replay(True)
    print("retry minus clean:", "position (m)", retry.q - clean.q,
          "slip (m)", retry.slip - clean.slip, "tangential impulse (N s)", retry_impulse - impulse)
