"""Enable the reference solver and export its active/sticking/sliding contact counts."""
import sys
from pathlib import Path

folder = Path(sys.argv[1])
for name in ("baseline.py", "push.py"):
    p = folder / name
    src = p.read_text()
    before = "SolverSemiImplicit(model, angular_damping=0.0)"
    if src.count(before) != 1:
        raise ValueError(f"Unexpected solver setup in {name}")
    src = src.replace(before, "SolverSemiImplicit(model, angular_damping=0.0, tangential_history=True)")
    if name == "push.py":
        src = src.replace("        writer.writerow((dt, t,", "        mode = solver.tangential_history.view.mode.numpy()\n        writer.writerow((dt, t,")
        src = src.replace("*map(float, vel[:3])))", "*map(float, vel[:3]), int((mode >= 0).sum()), int((mode == 1).sum())))")
        src = src.replace('"vy_m_s", "vz_m_s"))', '"vy_m_s", "vz_m_s", "active_contacts", "sliding_contacts"))')
    p.write_text(src)

task = folder.parent / "task.toml"
sources = [line.split()[1] for line in Path(__file__).with_name("history_sources.sha256").read_text().splitlines()]
check = f"cd /work/newton/_src/solvers && sha256sum {' '.join(sources)} > /work/output/history_sources.sha256"
s = task.read_text()
before = "(python -u /work/baseline.py"
if s.count(before) != 1:
    raise ValueError("Unexpected baseline collect command")
task.write_text(s.replace(before, f"({check} && python -u /work/baseline.py"))
