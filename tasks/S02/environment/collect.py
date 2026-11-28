"""Package the single editable module and the immutable public replay harness."""
import json
from pathlib import Path

public=Path("/opt/s02")
paths=["arm.py","episode.py","cloud.py","assets/fr3_hand.urdf","assets/block.csv"]
candidate=Path("/work/coupling.py")
bundle={}
if candidate.is_file() and not candidate.is_symlink() and candidate.stat().st_size<=256_000:
    try:
        bundle["coupling.py"]=candidate.read_text()
    except (OSError,UnicodeError):
        pass
bundle.update({p:(public/p).read_text() for p in paths})
Path("/submission/bundle.json").write_text(json.dumps(bundle,sort_keys=True))
