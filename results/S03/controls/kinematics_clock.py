"""Negative control: even the clock is restored, but the contact spring leaks."""


def attempt(state, dt, advance):
    q = state.q.copy()
    v = state.v.copy()
    time = state.time
    accepted = advance(state, dt)
    if not accepted:
        state.q[:] = q
        state.v[:] = v
        state.time = time
    return accepted
