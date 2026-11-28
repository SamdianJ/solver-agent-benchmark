"""Install a candidate outside stock Newton; replay and measure in a separate sandbox."""
import hashlib
import json
import os
import pwd
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
sys.path.insert(0,"/tests")
from score import measure

LOG=Path("/logs/verifier")


def install(code):
    source=Path("/submission/bundle.json")
    if source.is_symlink() or not source.is_file() or source.stat().st_size>800_000:
        raise ValueError("Invalid submission")
    bundle=json.loads(source.read_bytes())
    expected=dict(line.split()[::-1] for line in Path("/tests/public.sha256").read_text().splitlines())
    if set(bundle)!=set(expected)|{"coupling.py"}:
        raise ValueError("Incomplete submission")
    for name in [*expected,"coupling.py"]:
        data=bundle[name].encode()
        digest=hashlib.sha256(data).hexdigest()
        if name in expected and digest!=expected[name]:
            raise ValueError("Changed replay harness")
        if name=="coupling.py" and len(data)>256_000:
            raise ValueError("Candidate too large")
        dest=code/name
        dest.parent.mkdir(exist_ok=True,parents=True)
        dest.write_bytes(data)
    return hashlib.sha256((code/"coupling.py").read_bytes()).hexdigest()


def replay(code, directory, name, args):
    user=pwd.getpwnam("solver")
    directory.mkdir()
    os.chown(directory,user.pw_uid,user.pw_gid)
    env={"PATH":"/usr/local/bin:/usr/bin:/bin","HOME":user.pw_dir,"OPENBLAS_NUM_THREADS":"1",
         "PYTHONDONTWRITEBYTECODE":"1","NUMBA_CACHE_DIR":user.pw_dir+"/.cache/numba"}
    trace=directory/"episode.npz"
    with (LOG/(name+".log")).open("wb") as log:
        subprocess.run([sys.executable,str(code/"episode.py"),"--out",str(trace),*args],
                       cwd=directory,env=env,user=user.pw_uid,group=user.pw_gid,extra_groups=[],
                       stdout=log,stderr=subprocess.STDOUT,check=True,timeout=200)
    if trace.is_symlink() or not trace.is_file() or trace.stat().st_size>32_000_000:
        raise ValueError("Invalid replay file")
    result=measure(trace, code/"assets/fr3_hand.urdf")
    shutil.copyfile(trace,LOG/(name+".npz"))
    return result


def main():
    LOG.mkdir(exist_ok=True,parents=True)
    LOG.parent.chmod(0o700)
    LOG.chmod(0o700)
    seed=int(os.environ.get("S02_SEED","1202"))
    report={"task_id":"S02","version":"0.2.0","seed":seed,"cases":{},"reward":0.,"success":False}
    try:
        with tempfile.TemporaryDirectory(prefix="s02-") as temp:
            root=Path(temp)
            root.chmod(0o711)
            code=root/"public"
            report["source_sha256"]=install(code)
            report["cases"]["public"]=replay(code,root/"a","public",[])
            rng=random.Random(seed)
            params={"mass":round(rng.uniform(.038,.056),5),"dy":round(rng.uniform(-.046,-.020),5),
                    "dx":round(rng.uniform(.085,.12),5),"friction":round(rng.uniform(.68,.92),4)}
            alt=np.loadtxt(code/"assets/block.csv",delimiter=",",skiprows=1)
            scale=rng.uniform(.92,1.06)
            alt[:,1]*=scale
            path=code/"variant.csv"
            np.savetxt(path,alt,delimiter=",",header="x,y,z",comments="")
            args=["--cloud",str(path),"--dt",".001",*[v for k,x in params.items() for v in ("--"+k,str(x))]]
            report["variation"]={**params,"width_scale":scale,"dt_s":.001}
            report["cases"]["variation"]=replay(code,root/"b","variation",args)
        report["success"]=all(v["success"] for v in report["cases"].values())
        report["reward"]=sum(v["reward"] for v in report["cases"].values())/2
    except (ValueError,OSError,KeyError,TypeError,subprocess.SubprocessError) as error:
        report["hard_failure"]=str(error)[:500]
    (LOG/"score.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    (LOG/"reward.txt").write_text(f'{report["reward"]:.8f}\n')
    print(json.dumps(report,allow_nan=False))


if __name__=="__main__":
    main()
