"""Commit successful trials and restore rejected trials in the caller's buffers."""


def attempt(state, dt, advance):
    q = state.q.copy()
    v = state.v.copy()
    slip = state.slip.copy()
    time = state.time
    accepted = advance(state, dt)
    if not accepted:
        state.q[:] = q
        state.v[:] = v
        state.slip[:] = slip
        state.time = time
    return accepted
