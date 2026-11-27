"""Install the S01 history law into the exact Newton 1.8.0 sources."""
import difflib
import hashlib
import sys
from pathlib import Path

root, output = map(Path, sys.argv[1:])
base = root / "_src/solvers"
hashes = {
    "semi_implicit/kernels_contact.py": "42543200c4fbc7fb1d352688659d63af489b234e7ecda09bf087749659dde21c",
    "semi_implicit/solver_semi_implicit.py": "2990803703e88b003dcaa24d769ca58606ac51474c9f01d6bbcf186f0964bd0e",
    "featherstone/solver_featherstone.py": "140a5be565fa45963357485ffc2e91cbe52dfc43e42794a4710e45386ad0af82",
}
original = {}
for path, expected in hashes.items():
    data = (base / path).read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Expected pristine Newton 1.8.0 source at {path}")
    original[path] = data.decode()


def edit(src, before, after, count=1):
    if src.count(before) != count:
        raise ValueError(f"Unexpected source around {before!r}")
    return src.replace(before, after)


modified = {}
kernel, solver, feather = hashes
s = original[kernel]
s = edit(s, "from ...sim import Contacts, Model, State", "from ...sim import Contacts, Model, State\nfrom .tangential import HistoryView, history_force")
s = edit(s, "    rigid_contact_friction_scale: wp.array[float],\n", "    rigid_contact_friction_scale: wp.array[float],\n    history: HistoryView,\n", 2)
s = edit(s, "    tid: int,\n):\n\n    count = contact_count[0]", """    tid: int,
):
    if history.current:
        history.current[tid] = wp.spatial_vector()
        history.mode[tid] = -1
    count = contact_count[0]""")
s = edit(s, "        if friction_limit > 0.0 and kf > 0.0:", """        if history.current and friction_limit > 0.0 and ke > 0.0:
            ft = history_force(history, tid, n, vt, ke, kf, friction_limit)
        elif friction_limit > 0.0 and kf > 0.0:""")
s = edit(s, "        rigid_contact_friction_scale,\n        force_in_world_frame,", "        rigid_contact_friction_scale,\n        history,\n        force_in_world_frame,")
s = edit(s, "    body_qd: wp.array | None = None,\n):\n    if contacts is not None and contacts.rigid_contact_max:", "    body_qd: wp.array | None = None,\n    history=None,\n):\n    if contacts is not None and contacts.rigid_contact_max:")
modified[kernel] = edit(s, "                contacts.rigid_contact_friction,\n", "                contacts.rigid_contact_friction,\n                history if history is not None else HistoryView(),\n")
s = original[solver]
s = edit(s, "from .kernels_body import (", "from .tangential import TangentialHistory\nfrom .kernels_body import (")
s = edit(s, "        enable_tri_contact: bool = True,", "        enable_tri_contact: bool = True,\n        tangential_history: bool = False,")
s = edit(s, "            enable_tri_contact: Enable triangle contact. Defaults to True.", "            enable_tri_contact: Enable triangle contact. Defaults to True.\n            tangential_history: Enable a tangential spring for matched rigid contacts.")
s = edit(s, "        super().__init__(model=model)", "        super().__init__(model=model)\n        self.tangential_history = TangentialHistory() if tangential_history else None")
modified[solver] = edit(s, "            eval_body_contact_forces(model, state_in, contacts, body_f_out=body_f_work)", """            history = self.tangential_history
            view = history.begin(contacts, dt) if history is not None else None
            eval_body_contact_forces(model, state_in, contacts, body_f_out=body_f_work, history=view)
            if history is not None:
                history.finish()""")
modified[feather] = edit(original[feather], "                            contacts.rigid_contact_friction,\n", "                            contacts.rigid_contact_friction,\n                            kernels_contact.HistoryView(),\n")
new_module = "semi_implicit/tangential.py"
if (base / new_module).exists():
    raise ValueError("Tangential module already exists")
original[new_module] = ""
modified[new_module] = Path(__file__).with_name("tangential.py").read_text()
diff = []
for path, contents in modified.items():
    filename = f"newton/_src/solvers/{path}"
    diff.extend(difflib.unified_diff(original[path].splitlines(True), contents.splitlines(True),
                fromfile=f"a/{filename}" if original[path] else "/dev/null", tofile=f"b/{filename}"))
    (base / path).write_text(contents)
output.write_text("".join(diff))
