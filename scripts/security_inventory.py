"""Export actual installed versions for an audit run in a separate tool env.

Run in isolated target interpreter: python -I scripts/security_inventory.py OUT.
Only the local zae-engine wheel is excluded. CPU local version labels are
normalized to the public torch/torchvision version for PyPI advisory queries;
the actual installed version is recorded as a comment.
"""
from importlib.metadata import distributions
from pathlib import Path
import re
import sys


def normalized_name(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def main(output):
    installed = {}
    for dist in distributions():
        name = normalized_name(dist.metadata["Name"])
        version = dist.version
        if name == "zae-engine":
            continue
        if name in installed and installed[name] != version:
            raise RuntimeError(f"Conflicting installed distributions: {name}")
        installed[name] = version
    lines = ["# Installed environment (local zae-engine source wheel excluded from third-party audit)."]
    for name, version in sorted(installed.items()):
        public = version.removesuffix("+cpu") if name in {"torch", "torchvision"} else version
        if public != version:
            lines.append(f"# {name} actual version: {version}")
        lines.append(f"{name}=={public}")
    if not installed:
        raise RuntimeError("No installed packages to audit")
    Path(output).write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    if len(sys.argv) != 2 or not sys.flags.isolated:
        sys.exit("Usage: python -I scripts/security_inventory.py OUTPUT")
    main(sys.argv[1])
