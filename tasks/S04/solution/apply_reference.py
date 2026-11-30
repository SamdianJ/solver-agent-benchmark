"""Install the S04 contact refresh into the exact Newton 1.8.0 VBD sources."""
import difflib
import hashlib
import sys
from pathlib import Path

root, output = map(Path, sys.argv[1:])
base = root / "_src/solvers"
solver_path = "vbd/solver_vbd.py"
module_path = "vbd/contact_refresh.py"
expected = "f517ad23e21685cbc3581d93eaeeeb7d94602c4c7c95100c8de7aed3990b21d8"
data = (base / solver_path).read_bytes()
if hashlib.sha256(data).hexdigest() != expected:
    raise ValueError(f"Expected pristine Newton 1.8.0 source at {solver_path}")
if (base / module_path).exists():
    raise ValueError("Contact refresh module already exists")
original = data.decode()


def edit(src, before, after, count=1):
    if src.count(before) != count:
        raise ValueError(f"Unexpected source around {before!r}")
    return src.replace(before, after)


s = original
s = edit(s, "from . import particle_vbd_kernels, rigid_vbd_kernels, vbd_coupling_kernels\n",
         "from . import particle_vbd_kernels, rigid_vbd_kernels, vbd_coupling_kernels\n"
         "from .contact_refresh import refresh_particle_shape_contacts\n")
s = edit(s, """            soft_due=soft_due,
            preserve_history=self.rigid_contact_history,
        )
""", """            soft_due=soft_due,
            preserve_history=self.rigid_contact_history,
        )
        self._refresh_particle_shape_contacts(state_in, state_out, contacts)
""")
s = edit(s, """                state_in, state_out, contacts, dt, rigid_due=rigid_due, soft_due=soft_due, preserve_history=True
            )
""", """                state_in, state_out, contacts, dt, rigid_due=rigid_due, soft_due=soft_due, preserve_history=True
            )
            self._refresh_particle_shape_contacts(state_in, state_out, contacts)
""")
s = edit(s, """    def _refresh_collision_sets(
        self,
""", '''    def _refresh_particle_shape_contacts(self, state_in: State, state_out: State, contacts: Contacts | None):
        """Move every particle-shape contact to the closest surface point of the current iterate.

        Detection runs once per step on the step-start configuration, so its contact planes
        drift away from the surface while bodies rotate and particles slide over curved shapes.
        Rigid-soft DAT certifies its division planes from the detection-time records, so the
        records stay frozen while it is enabled.
        """
        model = self.model
        if contacts is None or contacts.soft_contact_max == 0 or model.particle_count == 0:
            return
        if self.rigid_soft_enable_dat:
            return
        view = self._rigid_iterate_view(state_in, state_out)
        body_q = view.body_q
        if body_q is None:
            if self._empty_body_q is None:
                self._empty_body_q = wp.empty(0, dtype=wp.transform, device=self.device)
            body_q = self._empty_body_q
        wp.launch(
            kernel=refresh_particle_shape_contacts,
            dim=contacts.soft_contact_max,
            inputs=[
                contacts.soft_contact_count,
                contacts.soft_contact_max,
                contacts.soft_contact_indices,
                contacts.soft_contact_shape,
                view.particle_q,
                body_q,
                model.shape_body,
                model.shape_transform,
                model.shape_type,
                model.shape_scale,
            ],
            outputs=[contacts.soft_contact_body_pos, contacts.soft_contact_body_vel, contacts.soft_contact_normal],
            device=self.device,
        )

    def _refresh_collision_sets(
        self,
''')
s = edit(s, "        self.rigid_soft_contact_use_log_barrier = bool(rigid_soft_contact_use_log_barrier)\n",
         "        self.rigid_soft_contact_use_log_barrier = bool(rigid_soft_contact_use_log_barrier)\n"
         "        self._empty_body_q = None\n")
modified = {solver_path: s, module_path: Path(__file__).with_name("contact_refresh.py").read_text()}
sources = {solver_path: original, module_path: ""}
diff = []
for path, contents in modified.items():
    filename = f"newton/_src/solvers/{path}"
    diff.extend(difflib.unified_diff(sources[path].splitlines(True), contents.splitlines(True),
                fromfile=f"a/{filename}" if sources[path] else "/dev/null", tofile=f"b/{filename}"))
    (base / path).write_text(contents)
output.write_text("".join(diff))
