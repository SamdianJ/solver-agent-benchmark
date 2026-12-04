"""Copy a task for an agent rollout, with the network controlled by Harbor instead of compose.

    python scripts/make-rollout-copy.py tasks/S05 runs/rollout-tasks
    harbor run --yes -p runs/rollout-tasks/S05 -e docker -a <agent> -m <model> --allow-agent-host <host> ...

Every task's agent container is cut off from the network in compose (`network_mode: none`), which
also keeps an installed agent from reaching its model API. The copy drops that line so Harbor's
egress sidecar can route the agent container, and declares `network_mode = "no-network"` in
task.toml for the agent environment, the agent phase and the verifier: the agent then reaches only
the hosts passed with --allow-agent-host, and the verifier has no network at all. The task itself,
its tests and its scoring are copied unchanged.
"""
import argparse
import re
import shutil
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("task", type=Path, help="task directory, e.g. tasks/S05")
    parser.add_argument("root", type=Path, help="directory for the copies, e.g. runs/rollout-tasks")
    args = parser.parse_args()
    dst = args.root / args.task.name
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(args.task, dst, ignore=shutil.ignore_patterns("__pycache__"))
    compose = dst / "environment/docker-compose.yaml"
    text = compose.read_text()
    new = text.replace("  main:\n    network_mode: none\n", "  main: {}\n")
    if new == text:
        raise SystemExit(f"{compose}: no 'main: network_mode: none' block to replace")
    compose.write_text(new)
    toml = dst / "task.toml"
    text = toml.read_text()
    for section in ("[environment]", "[agent]", "[verifier.environment]"):
        pattern = re.compile(rf"^{re.escape(section)}\n", re.M)
        if len(pattern.findall(text)) != 1:
            raise SystemExit(f"{toml}: expected exactly one {section} section")
        text = pattern.sub(f'{section}\nnetwork_mode = "no-network"\n', text)
    toml.write_text(text)
    print(f"{dst} ready")


if __name__ == "__main__":
    main()
