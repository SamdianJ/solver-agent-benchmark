"""History-dependent tangential force for matched Newton rigid contacts in S01."""
import warp as wp


@wp.struct
class HistoryView:
    previous: wp.array[wp.spatial_vector]  # elastic displacement and normal
    current: wp.array[wp.spatial_vector]
    mode: wp.array[int]  # -1 inactive, 0 sticking, 1 sliding
    match: wp.array[int]
    generation: wp.array[int]
    parent_generation: wp.array[int]
    saved_generation: wp.array[int]
    dt: float


class TangentialHistory:
    def __init__(self):
        self.contacts = None
        self.view = HistoryView()

    def begin(self, contacts, dt):
        if contacts is None or not contacts.rigid_contact_max:
            self.contacts = None
            self.view = HistoryView()
            return self.view
        if contacts.rigid_contact_match_index is None:
            raise ValueError("Tangential history requires collision contact matching")
        if contacts is not self.contacts or len(self.view.previous) != contacts.rigid_contact_max:
            cap = contacts.rigid_contact_max
            device = contacts.contact_generation.device
            self.view = HistoryView()
            self.view.previous = wp.zeros(cap, dtype=wp.spatial_vector, device=device)
            self.view.current = wp.empty_like(self.view.previous)
            self.view.mode = wp.empty(cap, dtype=int, device=device)
            self.view.saved_generation = wp.full(1, -1, dtype=int, device=device)
            self.contacts = contacts
        self.view.match = contacts.rigid_contact_match_index
        self.view.generation = contacts.contact_generation
        self.view.parent_generation = contacts.rigid_contact_match_generation
        self.view.dt = dt
        return self.view

    def finish(self):
        if self.contacts is not None:
            # Fixed buffer addresses also work when a step is replayed.
            wp.copy(self.view.previous, self.view.current)
            wp.copy(self.view.saved_generation, self.view.generation)


@wp.func
def tangent_displacement(h: HistoryView, i: int, n: wp.vec3):
    old = int(-1)
    saved = h.saved_generation[0]
    if saved >= 0:
        if saved == h.generation[0]:
            old = i  # another integration substep with the same geometry
        elif saved == h.parent_generation[0]:
            old = h.match[i]
    displacement = wp.vec3(0.0)
    if old >= 0 and old < h.previous.shape[0]:
        previous = h.previous[old]
        previous_n = wp.spatial_bottom(previous)
        alignment = wp.dot(previous_n, n)
        if wp.dot(previous_n, previous_n) > 0.5 and alignment > -0.999:
            # Parallel transport by the shortest rotation from the old normal to n.
            xi = wp.spatial_top(previous)
            displacement = xi - (previous_n + n) * (wp.dot(xi, n) / (1.0 + alignment))
    return displacement


@wp.func
def history_force(h: HistoryView, i: int, n: wp.vec3, vt: wp.vec3, kt: float, kf: float, limit: float):
    # Four equal supports on the S01 slider: 2*kf gives a near-critically damped translation.
    damping = 2.0 * kf
    xi = tangent_displacement(h, i, n) + h.dt * vt
    trial = kt * xi + damping * vt
    force = trial
    mode = int(0)
    trial_sq = wp.dot(trial, trial)
    if trial_sq > limit * limit:
        mode = 1
        direction = trial / wp.sqrt(trial_sq)
        force = limit * direction
        # Return to the cone. Only the elastic part carries into the next step.
        # A dashpot that saturates the entire cone must not preload a reversed spring.
        elastic_load = wp.clamp(limit - damping * wp.dot(vt, direction), 0.0, limit)
        xi = (elastic_load / kt) * direction
    h.current[i] = wp.spatial_vector(xi, n)
    h.mode[i] = mode
    return force
