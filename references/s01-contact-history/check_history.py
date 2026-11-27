"""Exercise contact remapping, elastic return and actual separation on the Warp CPU."""
import numpy as np
import warp as wp
import newton

from baseline import build_slider
from newton._src.solvers.semi_implicit.tangential import HistoryView, TangentialHistory, history_force, tangent_displacement


@wp.kernel
def inspect_memory(h: HistoryView, normals: wp.array[wp.vec3], output: wp.array[wp.vec3]):
    i = wp.tid()
    output[i] = tangent_displacement(h, i, normals[i])


@wp.kernel
def force_at_point(h: HistoryView, velocity: wp.vec3, cap: float, output: wp.array[wp.vec3]):
    output[0] = history_force(h, 0, wp.vec3(0., 0., 1.), velocity, 50000., 100., cap)


def check():
    model, _ = build_slider(0.0, 100.0)
    collision = newton.CollisionPipeline(model, contact_matching="latest")
    contacts = collision.contacts()
    hist = TangentialHistory()
    h = hist.begin(contacts, 0.0005)
    old = np.zeros((contacts.rigid_contact_max, 6), dtype=np.float32)
    old[:2] = [[1,0,0,0,0,1], [0,2,0,0,0,1]]
    h.previous.assign(old)
    index = np.full(len(old), -1, dtype=np.int32)
    index[:2] = [1,0]
    h.match.assign(index)
    h.generation.fill_(12)
    h.parent_generation.fill_(11)
    h.saved_generation.fill_(11)
    normals = wp.array([[0.,0.,1.], [1.,0.,0.], [0.,0.,1.]], dtype=wp.vec3, device="cpu")
    out = wp.zeros(3, dtype=wp.vec3, device="cpu")

    def read():
        wp.launch(inspect_memory, 3, inputs=[h, normals, out], device="cpu")
        return out.numpy().copy()

    np.testing.assert_allclose(read(), [[0,2,0],[0,0,-1],[0,0,0]], atol=1e-7)
    h.saved_generation.fill_(10)
    np.testing.assert_array_equal(read(), 0)
    h.saved_generation.fill_(12)
    np.testing.assert_allclose(read()[:2], [[1,0,0],[0,2,0]], atol=1e-7)
    h.previous.zero_()
    # Apply a small tangential increment and then hold at exactly zero velocity.
    def apply(v, cap):
        wp.launch(force_at_point, 1, inputs=[h, wp.vec3(v,0,0), cap, out], device="cpu")
        hist.finish()
        return out.numpy()[0].copy(), int(h.mode.numpy()[0])

    force, mode = apply(0.001, 1.0)
    assert 0 < force[0] < 1 and mode == 0
    force, mode = apply(0, 1.0)
    np.testing.assert_allclose(force, [0.025,0,0], atol=1e-6)
    assert mode == 0
    force, mode = apply(-2, 1.0)
    np.testing.assert_allclose(force, [-1,0,0], atol=1e-6)
    assert mode == 1
    np.testing.assert_allclose(h.previous.numpy()[0,:3], 0, atol=1e-9)

    # Break every preloaded box/plane contact and verify its row memory is cleared.
    solver = newton.solvers.SolverSemiImplicit(model, angular_damping=0.0, tangential_history=True)
    state, scratch = model.state(), model.state()
    control = model.control()
    def step():
        nonlocal state, scratch
        state.clear_forces()
        collision.collide(state, contacts)
        solver.step(state, scratch, control, contacts, 0.0005)
        state, scratch = scratch, state

    for _ in range(800):
        step()
    memory = solver.tangential_history.view
    assert (memory.mode.numpy() >= 0).sum() == 4
    preload = memory.previous.numpy().copy()
    preload[:4, 0] = 1e-5
    memory.previous.assign(preload)
    pose = state.body_q.numpy().copy()
    pose[0,2] += 0.1
    state.body_q.assign(pose)
    step()
    np.testing.assert_array_equal(memory.mode.numpy(), -1)
    np.testing.assert_array_equal(memory.previous.numpy(), 0)
    pose[0,2] -= 0.1
    state.body_q.assign(pose)
    state.body_qd.zero_()
    step()
    assert (memory.mode.numpy() == 0).sum() == 4
    np.testing.assert_allclose(memory.previous.numpy()[:, :3], 0, atol=1e-10)
    print("PASS: reordered rows, rotated normal, skipped generation, repeated geometry, new rows, static traction, reverse sliding, lift and recontact")


if __name__ == "__main__":
    check()
