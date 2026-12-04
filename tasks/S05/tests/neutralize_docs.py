"""Remove the statements of the S05 cause from the documentation of the installed Newton 1.8.0.

Runs once while the image is built, in the agent and the verifier image alike. Only comments and
docstrings of sdf_texture.py change: the script checks that the module minus its docstrings parses
to the same tree, so every kernel and every result stays the same. The wheel record gets the new
hash and size so the edit does not show as a damaged install.

Usage: python neutralize_docs.py <site-packages>
"""
import ast
import base64
import hashlib
import sys
from pathlib import Path

NAME = "newton/_src/geometry/sdf_texture.py"
STOCK_SHA256 = "a83012a541b7c630ec379cf27d718ee8b4adf76337db4f801def9410316a5d35"
EDITS = [
    (
        """#   X samples, followed by a float32 trilinear blend. Most accurate; avoids
#   the 8-bit fixed-point interpolation weights the texture unit's hardware
#   filter uses. Default for hydroelastic contact, where contact-force
#   precision feeds back into the stress integration over the volume.
""",
        """#   X samples, followed by a trilinear blend and an analytical gradient.
#   Default for hydroelastic contact.
""",
    ),
    (
        """#   centred-difference samples for the gradient. Far fewer texture fetches
#   per query in principle; routes everything through the GPU's filter unit
#   (8-bit fixed-point interpolation weights). Used by the mesh-SDF
#   narrow phase, where the small extra jitter is absorbed by PGS.
""",
        """#   centred-difference samples for the gradient. Far fewer texture fetches
#   per query. Used by the mesh-SDF narrow phase.
""",
    ),
    (
        """    so the caller can perform full float32 trilinear interpolation, avoiding
    the 8-bit fixed-point weight precision of CUDA hardware texture filtering.
""",
        """    so the caller can perform the trilinear interpolation itself.
""",
    ),
    (
        '"""Sample a paired SDF with hardware Z filtering and float32 X/Y blends."""',
        '"""Sample a paired SDF with hardware Z filtering and software X/Y blends."""',
    ),
    (
        """    coordinate; the texture unit returns the trilinearly filtered value
    using its 8-bit fixed-point interpolation weights. Eight times fewer
    texture fetches than :func:`texture_sample_sdf` for the value-only
    path; the small interpolation-weight precision loss (~1/256
    relative) is harmless in PGS / TGS contact solvers but should be
    avoided in stress-integration paths like hydroelastic contact.
""",
        """    coordinate; the texture unit returns the trilinearly filtered value.
    Eight times fewer texture fetches than :func:`texture_sample_sdf`
    for the value-only path.
""",
    ),
]


def code_tree(text):
    """Dump of the module with every docstring removed."""
    tree = ast.parse(text)
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if (isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and body
                and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)):
            node.body = body[1:] or [ast.Pass()]
    return ast.dump(tree)


def main():
    site = Path(sys.argv[1])
    path = site / NAME
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != STOCK_SHA256:
        raise SystemExit(f"{path} is not the Newton 1.8.0 file this script edits")
    stock = raw.decode("utf-8")
    text = stock
    for old, new in EDITS:
        if text.count(old) != 1:
            raise SystemExit(f"{NAME}: expected exactly one {old.strip().splitlines()[0]!r}")
        text = text.replace(old, new)
    if code_tree(text) != code_tree(stock):
        raise SystemExit(f"{NAME}: the edits changed code, not only documentation")
    data = text.encode("utf-8")
    path.write_bytes(data)

    records = list(site.glob("newton-*.dist-info/RECORD"))
    if len(records) != 1:
        raise SystemExit(f"Expected one Newton wheel record in {site}, found {len(records)}")
    digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
    lines = records[0].read_bytes().decode("utf-8").splitlines(keepends=True)  # keep the CRLF endings
    hits = [i for i, line in enumerate(lines) if line.startswith(NAME + ",")]
    if len(hits) != 1:
        raise SystemExit(f"{records[0]}: expected one entry for {NAME}")
    ending = lines[hits[0]][len(lines[hits[0]].rstrip("\r\n")):]
    lines[hits[0]] = f"{NAME},sha256={digest},{len(data)}{ending}"
    records[0].write_bytes("".join(lines).encode("utf-8"))
    print(f"{NAME}: {len(EDITS)} documentation edits, sha256 {hashlib.sha256(data).hexdigest()}")


if __name__ == "__main__":
    main()
