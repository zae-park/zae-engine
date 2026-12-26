"""Resolve declared Poetry groups/extras for the complete audit environment.

Run using isolated, pinned poetry-core (not in the audited environment).
The combined scope follows metadata, including newly added groups and extras.
"""
import sys
from pathlib import Path

from poetry.core.factory import Factory


def main(directory):
    package = Factory().create_poetry().package
    groups = sorted(package.dependency_group_names(include_optional=True) - {"main"})
    dependencies = sorted(
        {dep.to_pep_508() for group in groups for dep in package.dependency_group(group).dependencies}
    )
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "groups.txt").write_text("\n".join(dependencies) + "\n", encoding="utf-8")
    (directory / "extras.txt").write_text(",".join(sorted(package.extras)) + "\n", encoding="utf-8")
    print(f"Declared groups: {groups}; extras: {sorted(package.extras)}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python scripts/security_groups.py OUTPUT_DIRECTORY")
    main(sys.argv[1])
