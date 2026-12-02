"""Static audit of submitted geometry modules: an allowlist applied to every changed statement.

The scene driver runs the submission in its own process, so submitted code must not be able
to reach the driver, the file system, other processes or other modules' objects. Python is
too dynamic for a blocklist, so the audit allows a small language subset instead, and only
where the submission differs from Newton 1.8.0: a statement whose text (AST) occurs in the
stock module is accepted unchanged; every other statement must use the subset below. The
subset covers what a contact fix needs: Warp functions and kernels, rebinding names,
arithmetic, calls, and imports of warp, numpy, math, typing and of names from Newton modules.

Rejected in a changed or new statement:
- statements other than assignments to names, subscript stores into objects that were not
  imported, ``self.<attr> = ...`` inside an undecorated ``__init__`` or ``_private`` method of a
  class (the only attribute store; the audit refuses dunder and underscore attributes on
  anything but ``self``, so such a method cannot be called with another object as ``self``),
  expressions, returns, if/for/while/with/try/raise/assert, function and class definitions with
  an allowlisted decorator, and allowlisted imports;
- binding the name ``self`` (assignment, loop, ``with``/``except``/``import ... as``), which
  would turn ``self.<attr> = ...`` into a store on another object;
- names of builtins outside SAFE_BUILTINS, and dunder names;
- attributes starting with an underscore (except ``self._x``), attributes named after risky
  modules or file, process and frame operations, attributes of any imported module other than
  warp (minus WARP_DENY), numpy (only NUMPY_ALLOW), math and typing;
- imports of other absolute modules, of Newton submodules as objects, of names that resolve to
  a module object through the source module's own imports (a re-exported ``np``), and of risky
  names. A re-exported class or function (``Axis`` through ``geometry.types``) is followed to its
  definition and accepted.
"""
import ast
import builtins
from collections import Counter
from pathlib import Path

SAFE_BUILTINS = {"abs", "all", "any", "bool", "classmethod", "dict", "enumerate", "float", "int", "isinstance",
                 "len", "list", "max", "min", "property", "range", "reversed", "round", "set", "sorted",
                 "staticmethod", "str", "sum", "super", "tuple", "zip", "None", "True", "False", "Ellipsis",
                 "ArithmeticError", "AssertionError", "Exception", "IndexError", "KeyError", "NotImplementedError",
                 "OverflowError", "RuntimeError", "TypeError", "ValueError", "ZeroDivisionError"}
FORBIDDEN_BUILTINS = frozenset(dir(builtins)) - SAFE_BUILTINS
ABSOLUTE_IMPORTS = {"__future__", "math", "numpy", "typing", "warp"}
WARP_DENY = {"build", "config", "context", "func_native", "get_module", "load_module", "native", "set_module_options",
             "utils"}
NUMPY_ALLOW = {"abs", "all", "allclose", "any", "arange", "argmax", "argmin", "array", "asarray", "bool_", "ceil",
               "clip", "concatenate", "cos", "cross", "cumsum", "dot", "dtype", "empty", "eye", "finfo", "float32",
               "float64", "floor", "full", "iinfo", "inf", "int8", "int16", "int32", "int64", "isfinite", "isnan",
               "linalg", "linspace", "max", "maximum", "mean", "min", "minimum", "nan", "ndarray", "newaxis", "ones",
               "pi", "prod", "round", "sign", "sin", "sqrt", "stack", "sum", "uint8", "uint16", "uint32", "uint64",
               "unique", "where", "zeros", "zeros_like", "ones_like", "empty_like", "full_like"}
RISKY_NAMES = {
    # modules
    "asyncio", "atexit", "builtins", "codecs", "concurrent", "contextlib", "copyreg", "ctypes", "fcntl", "functools",
    "gc", "glob", "importlib", "inspect", "io", "logging", "marshal", "mmap", "multiprocessing", "os", "pathlib",
    "pickle", "platform", "pty", "resource", "runpy", "select", "shutil", "signal", "site", "socket", "subprocess",
    "sys", "sysconfig", "tempfile", "threading", "traceback", "types", "warnings", "weakref", "zipfile",
    # file, process and frame operations
    "chmod", "chown", "currentframe", "dump", "environ", "excepthook", "exec", "execv", "execve", "f_back",
    "f_builtins", "f_code", "f_globals", "f_locals", "fdopen", "fork", "fromfile", "fromregex", "genfromtxt",
    "kill", "load", "loadtxt", "makedirs", "memmap", "mkdir", "open", "popen", "read", "read_bytes", "read_text",
    "remove", "rename", "replace_file", "rmtree", "save", "savetxt", "savez", "savez_compressed", "setprofile",
    "setsid", "settrace", "spawn", "symlink", "system", "tofile", "unlink", "write", "write_bytes", "write_text",
}
ALLOWED_STATEMENTS = (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.Expr, ast.Return, ast.If, ast.For, ast.While,
                      ast.Break, ast.Continue, ast.Pass, ast.FunctionDef, ast.ClassDef, ast.Import, ast.ImportFrom,
                      ast.Raise, ast.Assert, ast.With, ast.Try)
FORBIDDEN_EXPRESSIONS = (ast.Await, ast.Yield, ast.YieldFrom)
CHILD_FIELDS = ("body", "orelse", "finalbody", "handlers")
WARP_DECORATORS = {"func", "kernel", "struct"}


class AuditError(ValueError):
    pass


def _dump(node):
    return ast.dump(node, include_attributes=False)


def _statements(tree):
    return Counter(_dump(node) for node in ast.walk(tree) if isinstance(node, ast.stmt))


def _consume(counter, node):
    """Consume a matched statement and every statement nested in it."""
    for inner in ast.walk(node):
        if isinstance(inner, ast.stmt):
            key = _dump(inner)
            if counter[key] > 0:
                counter[key] -= 1


class _Auditor:
    def __init__(self, name, tree, stock_tree, package_dir, submitted):
        self.name = name
        self.stock = _statements(stock_tree) if stock_tree is not None else Counter()
        self.package_dir = package_dir
        self.submitted = submitted or {}  # file name -> source of every module in the submitted package
        self.modules = {}  # bound name -> absolute module root, for every absolute import in the module
        self.submodules = set()  # names bound to Newton submodules by relative imports
        self.imported = set()  # every name bound by an import
        self.functions = []  # (is_init_method) for each enclosing function of the statement being checked
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    bound = (alias.asname or alias.name).split(".")[0]
                    self.modules[bound] = alias.name.split(".")[0]
                    self.imported.add(bound)
            elif isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    bound = alias.asname or alias.name
                    self.imported.add(bound)
                    if node.level == 0:
                        self.modules[bound] = (node.module or "").split(".")[0]
                    elif self._is_submodule(node, alias.name):
                        self.submodules.add(bound)
        self.headers = {}
        if stock_tree is not None:
            for node in ast.walk(stock_tree):
                if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                    self.headers.setdefault(node.name, set()).update(_dump(e) for e in self._header(node))

    def fail(self, node, what):
        raise AuditError(f"Forbidden construct in {self.name}:{getattr(node, 'lineno', '?')}: {what}")

    def _base(self, directory, level, module):
        base = directory
        for _ in range(level - 1):
            base = base.parent
        for part in module.split(".") if module else []:
            base = base / part
        return base

    def _source_base(self, node):
        return self._base(self.package_dir, node.level, node.module)

    def _is_module_at(self, base, name):
        if base == self.package_dir and f"{name}.py" in self.submitted:
            return True
        return (base / f"{name}.py").is_file() or (base / name / "__init__.py").is_file()

    def _is_submodule(self, node, name):
        if self.package_dir is None:
            return False
        return self._is_module_at(self._source_base(node), name)

    def _module_file(self, base):
        """Source file of the module at ``base`` (a module path without suffix, or a package)."""
        if base.parent == self.package_dir and f"{base.name}.py" in self.submitted:
            return base.with_suffix(".py")
        if base.with_suffix(".py").is_file():
            return base.with_suffix(".py")
        if base == self.package_dir or (base / "__init__.py").is_file():
            return base / "__init__.py"
        return None

    def _module_text(self, path):
        if path.parent == self.package_dir and path.name in self.submitted:
            return self.submitted[path.name]
        return path.read_text(encoding="utf-8") if path.is_file() else None

    def _resolves_safely(self, path, name, depth=0):
        """True if ``name`` in the module at ``path`` is defined there or re-exported from such a module."""
        text = self._module_text(path) if path is not None and depth < 8 else None
        if text is None:
            return False
        for node in ast.walk(ast.parse(text)):
            if isinstance(node, ast.Import):
                if any((alias.asname or alias.name).split(".")[0] == name for alias in node.names):
                    return False
            elif isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    if alias.name == "*":
                        return False
                    if (alias.asname or alias.name) != name:
                        continue
                    if node.level == 0:
                        root = (node.module or "").split(".")[0]
                        if root not in ABSOLUTE_IMPORTS or node.module != root:
                            return False
                        try:
                            self.module_attribute(node, root, alias.name)
                        except AuditError:
                            return False
                    else:
                        base = self._base(path.parent, node.level, node.module)
                        if self._is_module_at(base, alias.name):
                            return False
                        if not self._resolves_safely(self._module_file(base), alias.name, depth + 1):
                            return False
        return True

    @staticmethod
    def _header(node):
        out = list(node.decorator_list)
        if isinstance(node, ast.ClassDef):
            return out + list(node.bases) + [k.value for k in node.keywords]
        args = node.args
        for arg in [*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg]:
            if arg is not None and arg.annotation is not None:
                out.append(arg.annotation)
        out += [d for d in [*args.defaults, *args.kw_defaults] if d is not None]
        if node.returns is not None:
            out.append(node.returns)
        return out

    # ---------------------------------------------------------------- statements

    def visit(self, statements, in_class=False):
        for node in statements:
            key = _dump(node)
            if self.stock[key] > 0:
                _consume(self.stock, node)
                continue
            self.check_statement(node)
            if isinstance(node, ast.FunctionDef):
                first = node.args.posonlyargs + node.args.args
                private = node.name == "__init__" or (node.name.startswith("_") and not node.name.startswith("__"))
                self.functions.append(in_class and private and not node.decorator_list and bool(first)
                                      and first[0].arg == "self")
                self.visit(node.body)
                self.functions.pop()
                continue
            if isinstance(node, ast.ClassDef):
                self.functions.append(False)
                self.visit(node.body, in_class=True)
                self.functions.pop()
                continue
            for field in CHILD_FIELDS:
                children = getattr(node, field, None) or []
                for child in children:
                    if isinstance(child, ast.ExceptHandler):
                        if child.name == "self":
                            self.fail(child, "rebinding self")
                        if child.type is not None:
                            self.expression(child.type)
                        self.visit(child.body)
                    else:
                        self.visit([child])

    def check_statement(self, node):
        if not isinstance(node, ALLOWED_STATEMENTS):
            self.fail(node, type(node).__name__)
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                if (alias.asname or alias.name.split(".")[0]) == "self":
                    self.fail(node, "rebinding self")
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] not in ABSOLUTE_IMPORTS:
                    self.fail(node, f"import {alias.name}")
            return
        if isinstance(node, ast.ImportFrom):
            self.check_import_from(node)
            return
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            self.check_definition(node)
            return
        if isinstance(node, ast.Assign):
            for target in node.targets:
                self.target(target)
            self.expression(node.value)
        elif isinstance(node, (ast.AugAssign, ast.AnnAssign)):
            self.target(node.target)
            for value in (node.value, getattr(node, "annotation", None)):
                if value is not None:
                    self.expression(value)
        elif isinstance(node, ast.For):
            self.target(node.target)
            self.expression(node.iter)
        elif isinstance(node, ast.With):
            for item in node.items:
                self.expression(item.context_expr)
                if item.optional_vars is not None:
                    self.target(item.optional_vars)
        else:
            for field, value in ast.iter_fields(node):
                if field in CHILD_FIELDS or value is None:
                    continue
                for part in value if isinstance(value, list) else [value]:
                    if isinstance(part, ast.AST):
                        self.expression(part)

    def check_import_from(self, node):
        for alias in node.names:
            name = alias.name
            if name == "*" or name.startswith("__") or name in RISKY_NAMES:
                self.fail(node, f"from {node.module} import {name}")
            if node.level == 0:
                root = (node.module or "").split(".")[0]
                if root not in ABSOLUTE_IMPORTS or node.module != root:
                    self.fail(node, f"from {node.module} import {name}")
                self.module_attribute(node, root, name)
            elif self._is_submodule(node, name):
                self.fail(node, f"import of the module object {name}")
            elif self.package_dir is None or not self._resolves_safely(
                    self._module_file(self._source_base(node)), name):
                self.fail(node, f"import of {name}, which does not resolve to a definition in {node.module or '.'}")

    def check_definition(self, node):
        stock_header = self.headers.get(node.name, set())
        for part in self._header(node):
            if _dump(part) not in stock_header:
                self.expression(part)
        for decorator in node.decorator_list:
            if _dump(decorator) in stock_header:
                continue
            target = decorator.func if isinstance(decorator, ast.Call) else decorator
            ok = (isinstance(target, ast.Name) and target.id in {"staticmethod", "classmethod", "property"}) or (
                isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name)
                and self.modules.get(target.value.id) == "warp" and target.attr in WARP_DECORATORS)
            if not ok:
                self.fail(decorator, "decorator outside wp.func, wp.kernel, wp.struct, staticmethod, classmethod, property")
        if isinstance(node, ast.ClassDef) and node.keywords:
            self.fail(node, "class keywords")

    # ---------------------------------------------------------------- targets and expressions

    def target(self, node):
        if isinstance(node, ast.Name):
            if node.id == "self":
                self.fail(node, "rebinding self")
            self.name_use(node)
        elif isinstance(node, (ast.Tuple, ast.List)):
            for element in node.elts:
                self.target(element)
        elif isinstance(node, ast.Starred):
            self.target(node.value)
        elif isinstance(node, ast.Subscript):
            root = node.value
            while isinstance(root, (ast.Attribute, ast.Subscript)):
                root = root.value
            if not isinstance(root, ast.Name) or root.id in self.imported:
                self.fail(node, "store into an imported object")
            self.expression(node.value)
            self.expression(node.slice)
        elif isinstance(node, ast.Attribute):
            in_init = bool(self.functions) and self.functions[-1]
            if not (in_init and isinstance(node.value, ast.Name) and node.value.id == "self"
                    and not node.attr.startswith("__")):
                self.fail(node, f"attribute store .{node.attr} outside self in __init__ or a private method")
        else:
            self.fail(node, f"assignment target {type(node).__name__}")

    def expression(self, root):
        for node in ast.walk(root):
            if isinstance(node, FORBIDDEN_EXPRESSIONS):
                self.fail(node, type(node).__name__)
            elif isinstance(node, ast.Name):
                self.name_use(node)
            elif isinstance(node, ast.Attribute):
                self.attribute(node)
            elif isinstance(node, ast.NamedExpr):
                self.target(node.target)
            elif isinstance(node, ast.comprehension):
                self.target(node.target)
            elif isinstance(node, (ast.Lambda,)):
                for arg in [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs]:
                    if arg.arg.startswith("__"):
                        self.fail(node, arg.arg)

    def name_use(self, node):
        if node.id in FORBIDDEN_BUILTINS or node.id.startswith("__"):
            self.fail(node, f"name {node.id}")
        if node.id in self.modules and self.modules[node.id] not in ABSOLUTE_IMPORTS:
            self.fail(node, f"use of module {node.id}")
        if node.id in RISKY_NAMES:
            self.fail(node, f"name {node.id}")

    def attribute(self, node):
        attr = node.attr
        base = node.value
        is_self = isinstance(base, ast.Name) and base.id == "self"
        if attr.startswith("__") or (attr.startswith("_") and not is_self):
            self.fail(node, f"attribute .{attr}")
        if attr in RISKY_NAMES:
            self.fail(node, f"attribute .{attr}")
        if isinstance(base, ast.Name) and base.id in self.modules:
            self.module_attribute(node, self.modules[base.id], attr)

    def module_attribute(self, node, root, attr):
        if root == "warp":
            if attr in WARP_DENY or attr.startswith("_"):
                self.fail(node, f"warp.{attr}")
        elif root == "numpy":
            if attr not in NUMPY_ALLOW:
                self.fail(node, f"numpy.{attr}")
        elif root not in {"math", "typing", "__future__"}:
            self.fail(node, f"attribute of module {root}")


def audit(name, text, stock_text=None, package_dir=None, submitted=None):
    """Raise AuditError if a changed or new statement leaves the allowed subset.

    ``package_dir`` is the stock directory of the module's package; ``submitted`` maps the file
    names of all submitted modules of that package to their sources, so relative imports from
    new or changed modules resolve against what will be installed.
    """
    tree = ast.parse(text, filename=name)
    stock_tree = ast.parse(stock_text, filename=name) if stock_text is not None else None
    auditor = _Auditor(name, tree, stock_tree, Path(package_dir) if package_dir is not None else None, submitted)
    auditor.visit(tree.body)
