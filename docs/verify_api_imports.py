"""Check catalogue imports in the isolated installed runtime environment."""
from importlib import import_module
import inspect
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from api_catalog import GROUPS

optional = {"WandBLoggerAddon", "NeptuneLoggerAddon"}
count = 0
skipped = []
for _, _, _, entries in GROUPS:
    for module, name, kind in entries:
        if name in optional:
            skipped.append(name)
            continue
        obj = getattr(import_module(module), name)
        if not callable(obj) or (kind == "class" and not inspect.isclass(obj)):
            raise TypeError(f"Unexpected object type: {module}.{name}")
        count += 1
print(f"Verified {count} installed public API imports. Explicit optional exclusions: {', '.join(skipped)}")
