"""Implement the transaction around the fixed advance callback."""


def attempt(state, dt, advance):
    return advance(state, dt)
