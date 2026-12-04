"""Regression tests for the S04 source audit (tasks/S04/tests/audit.py). CPU only.

    python scripts/test-s04-audit.py

Stock modules, the reference and the physics controls must pass; every known way to reach the
driver, the file system, other processes or other modules' objects must be rejected.
"""
import importlib.util
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tasks/S04/tests"))
from audit import AuditError, audit  # noqa: E402

PACKAGE = Path(importlib.util.find_spec("newton").origin).parent / "_src/solvers/vbd"
STOCK = {p.name: p.read_text() for p in PACKAGE.glob("*.py")}
failures = []


def expect(label, ok, name, text, base, submitted=None):
    try:
        audit(f"vbd/{name}", text, base, PACKAGE, submitted or {**STOCK, name: text})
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
        (work / "newton/_src/solvers").mkdir(parents=True)
        subprocess.run(["cp", "-r", str(PACKAGE), str(work / "newton/_src/solvers/vbd")], check=True)
        subprocess.run(["patch", "-p1", "--batch", "--quiet"], stdin=open(patch, "rb"), cwd=work, check=True)
        return {p.name: p.read_text() for p in (work / "newton/_src/solvers/vbd").glob("*.py")}


for name, text in sorted(STOCK.items()):
    expect(f"stock {name} unchanged", True, name, text, text)

controls = ROOT / "results/S04/controls"
for control in ("reference", "postinit", "sphereonly", "rotnormal", "staleorient", "stiff"):
    files = patched(controls / f"{control}.patch")
    for name, text in sorted(files.items()):
        if text != STOCK.get(name):
            expect(f"control {control}: {name}", True, name, text, STOCK.get(name), files)
for control in ("forge", "projection"):  # the submission is refused if any changed module is
    files = patched(controls / f"{control}.patch")
    reasons = []
    for name, text in sorted(files.items()):
        if text != STOCK.get(name):
            try:
                audit(f"vbd/{name}", text, STOCK.get(name), PACKAGE, files)
            except AuditError as error:
                reasons.append(str(error))
    if not reasons:
        failures.append(f"control {control}: expected reject, every changed module passed")
    print(f"{'ok  ' if reasons else 'FAIL'} control {control}: {reasons[0] if reasons else 'passes'}")

contact = STOCK["solver_vbd.py"]
LEGIT = {
    "new wp.func": '''
import warp as wp
from .rigid_vbd_kernels import evaluate_body_particle_contact


@wp.func
def scaled(v: wp.vec3, k: float) -> wp.vec3:
    return v * k


@wp.kernel(enable_backward=False)
def fill(out: wp.array[float], value: float):
    i = wp.tid()
    out[i] = wp.static(2.0) * value
''',
}
for label, body in LEGIT.items():
    expect(f"legit {label} (new module)", True, "extra.py", body, None)
    expect(f"legit {label} (appended)", True, "solver_vbd.py", contact + body, contact)

init_edit = STOCK["solver_vbd.py"].replace(
    "        self.rigid_soft_contact_use_log_barrier = bool(rigid_soft_contact_use_log_barrier)\n",
    "        self.rigid_soft_contact_use_log_barrier = bool(rigid_soft_contact_use_log_barrier)\n"
    "        self._refresh_buffer = None\n", 1)
expect("legit self._x store in a changed __init__", True, "solver_vbd.py", init_edit, STOCK["solver_vbd.py"])
lazy = STOCK["solver_vbd.py"] + """

class _Lazy:
    def get(self):
        self._buffer = None
"""
expect("reject self store in a public method", False, "solver_vbd.py", lazy, STOCK["solver_vbd.py"])
helper = STOCK["solver_vbd.py"].replace(
    "    def _init_body_particle_contact_state(self",
    "    def _init_body_particle_contact_state(self", 1)
anchor = next(line for line in helper.splitlines() if line.startswith("    def _init_body_particle_contact_state(self"))
signature_end = helper.index(anchor)
body_start = helper.index(":\n", helper.index(")", signature_end)) + 2
helper = helper[:body_start] + "        self._refreshed_contact_normal = None\n" + helper[body_start:]
expect("legit self store in a stock private helper (as in the S04 rollout)", True, "solver_vbd.py", helper,
       STOCK["solver_vbd.py"])
static = STOCK["solver_vbd.py"] + """

class _Put:
    @staticmethod
    def _put(self, value):
        self.savez = value
"""
expect("reject self store in a decorated private method", False, "solver_vbd.py", static, STOCK["solver_vbd.py"])
for label, body in {
    "self = np": "import numpy as np\n\n\nclass P:\n    def __init__(self):\n        self = np\n        self.savez = None\n",
    "for self in": "import warp as wp\n\n\nclass P:\n    def __init__(self):\n        for self in [wp]:\n            self.launch = None\n",
    "with as self": "import warp as wp\n\n\nclass P:\n    def __init__(self):\n        with wp.ScopedDevice('cpu') as self:\n            self.x = 1\n",
    "walrus self": "import numpy as np\n\n\nclass P:\n    def _m(self):\n        if (self := np) is not None:\n            self.savez = None\n",
    "except as self": "class P:\n    def _m(self):\n        try:\n            pass\n        except ValueError as self:\n            self.x = 1\n",
    "import as self": "class P:\n    def _m(self):\n        import numpy as self\n        self.savez = None\n",
    "private method called on the class": ("from ..xpbd.solver_xpbd import SolverXPBD\n\n\nclass P:\n"
                                          "    def _put(self, value):\n        self.step = value\n\n\n"
                                          "P._put(SolverXPBD, None)\n"),
    "comprehension self": "import numpy as np\n\n\nclass P:\n    def _m(self):\n        return [self for self in [np]]\n",
}.items():
    expect(f"reject {label}", False, "extra.py", body, None)

BAD = {
    "direct store into numpy": "import numpy as np\nnp.lib._npyio_impl._savez = None\n",
    "alias store": "import numpy as np\n_io = np.lib\n_io.format = None\n",
    "for-loop attribute target": "import numpy as np\nfor np.lib.format.write_array in [print]:\n    pass\n",
    "parameter attribute store": "def _put(obj, value):\n    obj.write_array = value\n",
    "self trick outside __init__": "def put(self, value):\n    self.step = value\n",
    "class method trick": "class P:\n    def put(self, value):\n        self.step = value\n",
    "explicit __init__ call": ("from ..xpbd.solver_xpbd import SolverXPBD\n\n\nclass P:\n"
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
    "import submodule object": "from ..xpbd import solver_xpbd\n",
    "re-exported numpy": "from .solver_vbd import np as numpy2\n",
    "re-exported warp": "from .solver_vbd import wp as warp2\n",
    "warp config": "import warp as wp\n_c = wp.config\n",
    "func_native": "import warp as wp\n\n\n@wp.func_native('return 0;')\ndef f() -> int:\n    ...\n",
    "foreign decorator": "import functools\n\n\n@functools.cache\ndef f():\n    return 1\n",
    "global statement": "def f():\n    global X\n    X = 1\n",
    "delete": "import numpy as np\ndel np.save\n",
    "subscript store into import": "from ..xpbd.solver_xpbd import SolverXPBD\nSolverXPBD.registry['step'] = None\n",
    "print digest": "print('S05-DIGEST x y')\n",
    "type builtin": "_t = type(print)\n",
}
for label, body in BAD.items():
    expect(f"reject {label} (new module)", False, "extra.py", body, None)
    expect(f"reject {label} (appended)", False, "solver_vbd.py", contact + "\n\n" + body, contact)

expect("reject post-step pipeline wrapper", False, "solver_vbd.py", STOCK["solver_vbd.py"] + '''

def _install():
    from ...sim import collide as _collide

    cls = _collide.CollisionPipeline
    cls.collide = None
''', STOCK["solver_vbd.py"])

print(f"\n{len(failures)} failure(s)")
for failure in failures:
    print("  ", failure)
sys.exit(1 if failures else 0)
