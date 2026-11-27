"""Install the S01 low-speed law into a pinned Newton tree and emit its unified diff."""
import difflib
import hashlib
import sys
from pathlib import Path

KERNEL = Path("_src/solvers/semi_implicit/kernels_contact.py")
FEATHERSTONE = Path("_src/solvers/featherstone/solver_featherstone.py")
ORIGINAL = {
    KERNEL: "42543200c4fbc7fb1d352688659d63af489b234e7ecda09bf087749659dde21c",
    FEATHERSTONE: "140a5be565fa45963357485ffc2e91cbe52dfc43e42794a4710e45386ad0af82",
}

LOW_SPEED = """            elif quartic_low_speed:
                # Below the Coulomb cap, F/Fmax = 1 - (1 - speed/slip_limit)^4.
                # Factor out velocity to keep the force well defined at rest.
                gain = 4.0 * kf
                if speed_sq > 0.0:
                    u = 1.0 - wp.sqrt(speed_sq) / slip_limit
                    gain = kf * (1.0 + u) * (1.0 + u * u)
                ft = gain * vt
"""


def replace(text, old, new, count=1):
    if text.count(old) != count:
        raise ValueError(f"Unexpected source around {old!r}")
    return text.replace(old, new)


def modify(file, source):
    if file == FEATHERSTONE:
        old = "                            contacts.rigid_contact_friction,\n                            False,\n"
        return replace(source, old, old + "                            False,  # quartic_low_speed\n")

    sig = "    force_in_world_frame: bool,\n    body_f: wp.array[wp.spatial_vector],\n"
    source = replace(source, sig, sig.replace("    body_f:", "    quartic_low_speed: bool,\n    body_f:"), 2)
    arg = "        force_in_world_frame,\n        body_f,\n        tid,"
    source = replace(source, arg, arg.replace("        body_f,", "        quartic_low_speed,\n        body_f,"))
    launch = "                contacts.rigid_contact_friction,\n                force_in_world_frame,\n"
    source = replace(source, launch, launch + "                True,  # quartic_low_speed for SolverSemiImplicit\n")
    capped = "                ft = vt * (friction_limit / wp.sqrt(speed_sq))\n"
    return replace(source, capped, capped + LOW_SPEED)


def main(root, diff_path):
    changes = {}
    diff = []
    for file, digest in ORIGINAL.items():
        path = root / file
        original = path.read_bytes()
        if hashlib.sha256(original).hexdigest() != digest:
            raise ValueError(f"Expected the stock Newton 1.8.0 file at {file}")
        source = original.decode()
        updated = modify(file, source)
        changes[path] = updated
        diff.extend(difflib.unified_diff(source.splitlines(True), updated.splitlines(True),
                                         f"a/newton/{file.as_posix()}", f"b/newton/{file.as_posix()}"))
    for path, updated in changes.items():
        path.write_bytes(updated.encode())
    diff_path.write_text("".join(diff))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
