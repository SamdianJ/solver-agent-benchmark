"""Install the S05 reference: float32-interpolated SDF samples in the mesh-SDF narrow phase."""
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


s = original
s = edit(s, "from ..geometry.sdf_texture import (\n",
         "from ..geometry.sdf_exact_sampling import (\n"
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

module = Path(__file__).with_name(module_path).read_text()
(base / contact_path).write_text(s)
shutil.copyfile(Path(__file__).with_name(module_path), base / module_path)
diff = difflib.unified_diff(original.splitlines(keepends=True), s.splitlines(keepends=True),
                            f"a/newton/_src/geometry/{contact_path}", f"b/newton/_src/geometry/{contact_path}")
new = difflib.unified_diff([], module.splitlines(keepends=True), "/dev/null", f"b/newton/_src/geometry/{module_path}")
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text("".join(diff) + "".join(new))
print(f"Reference installed; patch written to {output}")
