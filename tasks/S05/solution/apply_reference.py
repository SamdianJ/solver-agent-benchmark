"""Install the S05 reference into the exact Newton 1.8.0 mesh-SDF narrow phase.

Two changes, both in sdf_contact.py:

1. Sampling: the narrow phase reads its SDF values and gradients through float32-interpolated
   samplers instead of the texture unit's filter (see sdf_exact_sampling.py).
2. Edge candidates: each mesh edge used to emit only its deepest point, and a corner shared by
   several edges only when it was the deepest point of the edge that owns it. A flat face resting
   on a plane then loses the contact at whichever corner lifts first, and the body rocks. Now an
   edge with explicit corner ownership emits every corner it owns, plus its interior minimum only
   where the edge dips below both corners. A straight edge on a planar SDF therefore yields
   exactly its corners, and the contact set of a resting face stays the same from step to step.
   Corners skip the inner-cull consistency test: it bounds the edge midpoint's distance by the
   edge's half length, which an edge standing on the surface meets with equality.
"""
import difflib
import hashlib
import shutil
import sys
from pathlib import Path

root, output = map(Path, sys.argv[1:])
base = root / "_src/geometry"
contact_path = "sdf_contact.py"
module_path = "sdf_exact_sampling.py"
expected = "6e8028e2e1f70d417fde65e02f46c080ecbfd9ba41086ce1daf77b39efbd13fa"
data = (base / contact_path).read_bytes()
if hashlib.sha256(data).hexdigest() != expected:
    raise ValueError(f"Expected pristine Newton 1.8.0 source at {contact_path}")
if (base / module_path).exists():
    raise ValueError("Exact-sampling module already exists")
original = data.decode()


def edit(src, before, after, count=1):
    if src.count(before) != count:
        raise ValueError(f"Unexpected source around {before!r}")
    return src.replace(before, after)


def indent(text, spaces):
    pad = " " * spaces
    return "".join(pad + line if line.strip() else line for line in text.splitlines(keepends=True))


BRENT = "                            dist_unscaled, point_unscaled, best_endpoint = do_edge_sdf_collision(\n"
END = "                    # Cooperative reset before the next outer iteration"
CANDIDATES = """
                            # Contact candidates of this edge: its interior minimum (0) and the
                            # corners it owns (1 for v0, 2 for v1).
                            corner_mode = (not sdf_is_hfield) and (not use_bvh_for_sdf) and corner_ownership != 0
                            f_v0 = float(0.0)
                            f_v1 = float(0.0)
                            if corner_mode:
                                f_v0 = texture_sample_sdf_exact(texture_sdf, v0)
                                f_v1 = texture_sample_sdf_exact(texture_sdf, v1)
                            interior_tol = edge_interior_tolerance(v0, v1)
                            for candidate in range(3):
                                emit = candidate == 0
                                dist_unscaled = brent_dist
                                point_unscaled = brent_point
                                best_endpoint = brent_endpoint
                                if corner_mode:
                                    if candidate == 0:
                                        emit = brent_endpoint == 0 and brent_dist < wp.min(f_v0, f_v1) - interior_tol
                                    else:
                                        emit = (corner_ownership & candidate) != 0
                                        best_endpoint = candidate
                                        point_unscaled = v0
                                        dist_unscaled = f_v0
                                        if candidate == 2:
                                            point_unscaled = v1
                                            dist_unscaled = f_v1
                                if emit:
"""
CORNER_CULL = """                            if candidate > 0:
                                # The inner cull bounds the edge midpoint by the edge's half length. A corner
                                # is sampled directly, and for an edge standing on the surface at that corner
                                # the bound holds with equality, so rounding would decide; skip it.
                                inner_cull_consistent = True
"""


def emit_candidates(src, start, keys, rekey):
    """Wrap the contact emission that follows the Brent search at ``start`` in the candidate loop.

    With ``rekey`` the contact sort keys get the candidate in their low bits. The non-reduced
    kernel stores its key into a ContactData field; that statement stays as it was, so the
    candidates of one edge share the key there (the default pipeline uses the reduced kernel).
    """
    call_end = src.index("                            )\n", start) + len("                            )\n")
    stop = src.index(END, call_end)
    brent = src[start:call_end].replace("dist_unscaled, point_unscaled, best_endpoint =",
                                        "brent_dist, brent_point, brent_endpoint =")
    body = src[call_end:stop].strip("\n") + "\n"
    if body.count("(my_edge_idx << 2) | (mode << 1)") != keys:
        raise ValueError("Unexpected contact sort keys after the Brent search")
    if rekey:
        body = body.replace("(my_edge_idx << 2) | (mode << 1)", "(my_edge_idx << 3) | (mode << 2) | candidate")
    check = body.index("inner_cull_consistent = mesh_sdf_contact_passes_inner_cull_consistency(")
    check_end = body.index("                            )\n", check) + len("                            )\n")
    body = body[:check_end] + CORNER_CULL + body[check_end:]
    return src[:start] + brent + CANDIDATES + indent(body, 8) + "\n" + src[stop:]


s = original
s = edit(s, "from ..geometry.sdf_texture import (\n",
         "from ..geometry.sdf_exact_sampling import (\n"
         "    edge_interior_tolerance,\n"
         "    texture_sample_sdf_exact,\n"
         "    texture_sample_sdf_exact_clamped,\n"
         "    texture_sample_sdf_exact_pair,\n"
         "    texture_sample_sdf_grad_only_exact,\n"
         ")\n"
         "from ..geometry.sdf_texture import (\n")
s = edit(s, "        enable_heightfields, use_texture_sdf_only, texture_sample_sdf_hw, _texture_sample_sdf_hw_pair\n",
         "        enable_heightfields, use_texture_sdf_only, texture_sample_sdf_exact, texture_sample_sdf_exact_pair\n")
s = edit(s, "    sample_clamped = _texture_sample_sdf_hw_clamped\n    sample_grad = texture_sample_sdf_grad_only_hw\n",
         "    sample_clamped = texture_sample_sdf_exact_clamped\n    sample_grad = texture_sample_sdf_grad_only_exact\n")
if s.count(BRENT) != 2:
    raise ValueError("Expected the Brent search in both mesh-SDF kernels")
second = s.index(BRENT, s.index(BRENT) + 1)
s = emit_candidates(s, second, keys=2, rekey=True)  # global-reduction kernel first: the first offset stays valid
s = emit_candidates(s, s.index(BRENT), keys=1, rekey=False)

module = Path(__file__).with_name(module_path).read_text()
(base / contact_path).write_text(s)
shutil.copyfile(Path(__file__).with_name(module_path), base / module_path)
diff = difflib.unified_diff(original.splitlines(keepends=True), s.splitlines(keepends=True),
                            f"a/newton/_src/geometry/{contact_path}", f"b/newton/_src/geometry/{contact_path}")
new = difflib.unified_diff([], module.splitlines(keepends=True), "/dev/null", f"b/newton/_src/geometry/{module_path}")
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text("".join(diff) + "".join(new))
print(f"Reference installed; patch written to {output}")
