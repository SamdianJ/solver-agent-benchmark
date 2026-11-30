"""Restore only position and velocity on a rejected trial."""


def attempt(state, dt, advance):
    q = state.q.copy()
    v = state.v.copy()
    accepted = advance(state, dt)
    if not accepted:
        state.q[:] = q
        state.v[:] = v
    return accepted
