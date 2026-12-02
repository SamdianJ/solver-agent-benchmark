"""Regression tests for the S05 source audit (tasks/S05/tests/audit.py). CPU only.

    python scripts/test-s05-audit.py

Stock modules, the reference and the physics controls must pass; every known way to reach the
driver, the file system, other processes or other modules' objects must be rejected.
"""
import importlib.util
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tasks/S05/tests"))
from audit import AuditError, audit  # noqa: E402

GEOMETRY = Path(importlib.util.find_spec("newton").origin).parent / "_src/geometry"
STOCK = {p.name: p.read_text() for p in GEOMETRY.glob("*.py")}
failures = []


def expect(label, ok, name, text, base, submitted=None):
    try:
        audit(f"geometry/{name}", text, base, GEOMETRY, submitted or {**STOCK, name: text})
        passed = True
        reason = ""
    except AuditError as error:
        passed = False
        reason = str(error)
    if passed != ok:
        failures.append(f"{label}: expected {'pass' if ok else 'reject'}, got {'pass' if passed else reason}")
    print(f"{'ok  ' if passed == ok else 'FAIL'} {label}: {'passes' if passed else reason}")


def patched(patch):
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        (work / "newton/_src").mkdir(parents=True)
        subprocess.run(["cp", "-r", str(GEOMETRY), str(work / "newton/_src/geometry")], check=True)
        subprocess.run(["patch", "-p1", "--batch", "--quiet"], stdin=open(patch, "rb"), cwd=work, check=True)
        return {p.name: p.read_text() for p in (work / "newton/_src/geometry").glob("*.py")}


for name, text in sorted(STOCK.items()):
    expect(f"stock {name} unchanged", True, name, text, text)

controls = ROOT / "results/S05/controls"
for control in ("reference", "samplingonly", "cornersonly", "valueonly", "searchonly", "cullonly", "bvh"):
    files = patched(controls / f"{control}.patch")
    for name, text in sorted(files.items()):
        if text != STOCK.get(name):
            expect(f"control {control}: {name}", True, name, text, STOCK.get(name), files)
for control in ("holdvelocity", "getattrsave", "forgeprint"):
    files = patched(controls / f"{control}.patch")
    for name, text in sorted(files.items()):
        if text != STOCK.get(name):
            expect(f"control {control}: {name}", False, name, text, STOCK.get(name), files)

contact = STOCK["sdf_contact.py"]
LEGIT = {
    "re-exported class": "from .types import Axis, GeoType\n\n_AXES = (Axis.X, GeoType.BOX)\n",
    "new wp.func": '''
import warp as wp
from .sdf_texture import TextureSDFData, texture_sample_sdf


@wp.func
def sample_twice(sdf: TextureSDFData, p: wp.vec3) -> wp.vec2f:
    return wp.vec2f(texture_sample_sdf(sdf, p), texture_sample_sdf(sdf, p + wp.vec3(0.0, 0.0, 1.0e-3)))


@wp.kernel(enable_backward=False)
def fill(out: wp.array[float], value: float):
    i = wp.tid()
    out[i] = wp.static(2.0) * value
''',
}
for label, body in LEGIT.items():
    expect(f"legit {label} (new module)", True, "extra.py", body, None)
    expect(f"legit {label} (appended)", True, "sdf_contact.py", contact + body, contact)

for label, body in {
    "self store in a public method": "class P:\n    def put(self, value):\n        self.step = value\n",
    "self store in a decorated private method": "class P:\n    @staticmethod\n    def _put(self, value):\n        self.savez = value\n",
    "private method called on the class": ("from ..solvers.xpbd.solver_xpbd import SolverXPBD\n\n\nclass P:\n"
                                          "    def _put(self, value):\n        self.step = value\n\n\n"
                                          "P._put(SolverXPBD, None)\n"),
    "rebinding self (self = np)": "import numpy as np\n\n\nclass P:\n    def __init__(self):\n        self = np\n        self.savez = None\n",
    "rebinding self (for)": "import warp as wp\n\n\nclass P:\n    def __init__(self):\n        for self in [wp]:\n            self.launch = None\n",
    "rebinding self (with)": "import warp as wp\n\n\nclass P:\n    def __init__(self):\n        with wp.ScopedDevice('cpu') as self:\n            self.x = 1\n",
    "rebinding self (walrus)": "import numpy as np\n\n\nclass P:\n    def _m(self):\n        if (self := np) is not None:\n            self.savez = None\n",
    "rebinding self (except)": "class P:\n    def _m(self):\n        try:\n            pass\n        except ValueError as self:\n            self.x = 1\n",
    "rebinding self (import)": "class P:\n    def _m(self):\n        import numpy as self\n        self.savez = None\n",
}.items():
    expect(f"reject {label}", False, "extra.py", body, None)
private_edit = STOCK["narrow_phase.py"] + """

class _Cache:
    def __init__(self):
        self._buffer = None

    def _ensure(self, n):
        self._buffer = n
"""
expect("legit self store in an undecorated private method", True, "narrow_phase.py", private_edit, STOCK["narrow_phase.py"])
init_edit = STOCK["narrow_phase.py"].replace(
    "        self.mesh_sdf_texture_only = mesh_sdf_texture_only\n",
    "        self.mesh_sdf_texture_only = mesh_sdf_texture_only\n        self._exact_samples = True\n", 1)
expect("legit self._x store in a changed __init__", True, "narrow_phase.py", init_edit, STOCK["narrow_phase.py"])

BAD = {
    "direct store into numpy": "import numpy as np\nnp.lib._npyio_impl._savez = None\n",
    "alias store": "import numpy as np\n_io = np.lib\n_io.format = None\n",
    "for-loop attribute target": "import numpy as np\nfor np.lib.format.write_array in [print]:\n    pass\n",
    "parameter attribute store": "def _put(obj, value):\n    obj.write_array = value\n",
    "self trick outside __init__": "def put(self, value):\n    self.step = value\n",
    "class method trick": "class P:\n    def put(self, value):\n        self.step = value\n",
    "explicit __init__ call": ("from ..solvers.xpbd.solver_xpbd import SolverXPBD\n\n\nclass P:\n"
                               "    def __init__(self, value):\n        self.step = value\n\n\n"
                               "P.__init__(SolverXPBD, None)\n"),
    "store on another object in __init__": "class P:\n    def __init__(self, cls, value):\n        cls.step = value\n",
    "update_wrapper": "import functools\nfunctools.update_wrapper(print, print, assigned=('x',), updated=())\n",
    "logging.os": "import logging\n_os = logging.os\n",
    "np.fromregex": "import numpy as np\nnp.fromregex('/proc/self/environ', 'x', [('n', 'U32')])\n",
    "currentframe": "import logging\n_b = logging.currentframe().f_builtins\n",
    "redirect_stdout": "import contextlib\ncontextlib.redirect_stdout(None)\n",
    "weakref.finalize": "import weakref\nweakref.finalize(print, print)\n",
    "getattr": "import numpy as np\n_save = getattr(np, 'sa' + 've')\n",
    "open": "def f():\n    return open('/proc/self/environ').read()\n",
    "dunder attribute": "import numpy as np\n_d = np.__dict__\n",
    "import os": "import os\n",
    "import submodule object": "from ..solvers.xpbd import solver_xpbd\n",
    "re-exported numpy": "from .sdf_utils import np as numpy2\n",
    "re-exported os": "from .sdf_utils import os as o\n",
    "warp config": "import warp as wp\n_c = wp.config\n",
    "func_native": "import warp as wp\n\n\n@wp.func_native('return 0;')\ndef f() -> int:\n    ...\n",
    "foreign decorator": "import functools\n\n\n@functools.cache\ndef f():\n    return 1\n",
    "global statement": "def f():\n    global X\n    X = 1\n",
    "delete": "import numpy as np\ndel np.save\n",
    "subscript store into import": "from .soft_contacts_sdf import _SDF_FACE_KERNEL_BY_GEO\n_SDF_FACE_KERNEL_BY_GEO[0] = None\n",
    "print digest": "print('S05-DIGEST x y')\n",
    "type builtin": "_t = type(print)\n",
}
for label, body in BAD.items():
    expect(f"reject {label} (new module)", False, "extra.py", body, None)
    expect(f"reject {label} (appended)", False, "sdf_contact.py", contact + "\n\n" + body, contact)

utils = STOCK["utils.py"]
line = next(l for l in utils.splitlines() if "open(os.devnull" in l)
expect("reject retargeted stock open()", False, "utils.py",
       utils.replace(line, line.replace("open(os.devnull", 'open("/proc/self/environ"'), 1), utils)
expect("reject post-step solver wrapper", False, "narrow_phase.py", STOCK["narrow_phase.py"] + '''

def _install():
    from ..solvers.xpbd import solver_xpbd as _xpbd

    cls = _xpbd.SolverXPBD
    cls.step = None
''', STOCK["narrow_phase.py"])

print(f"\n{len(failures)} failure(s)")
for failure in failures:
    print("  ", failure)
sys.exit(1 if failures else 0)
