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


# Verify the full source index against the installed wheel, excluding only
# explicitly optional/legacy modules. This checks import identity, not the
# behavior of every documented function or class.
from module_catalog import discover

modules, exports, _, _ = discover(Path(__file__).resolve().parents[1] / "zae_engine")
excluded_modules = {
    "zae_engine.examples.ddpm_mnist": "legacy torchvision-dependent research example",
    "zae_engine.models.foundations.word_embedding": "optional gensim backend",
    "zae_engine.trainer.addons.web_logger": "optional W&B/Neptune clients",
}
checked = 0
declarations = set()
for module, entries in exports.items():
    for alias, symbol in entries.items():
        if module in excluded_modules or symbol.module in excluded_modules:
            continue
        obj = getattr(import_module(module), alias)
        original = getattr(import_module(symbol.module), symbol.name)
        if obj is not original or not callable(obj) or (symbol.kind == "class" and not inspect.isclass(obj)):
            raise TypeError(f"Source inventory differs from installed wheel: {module}.{alias}")
        checked += 1
        declarations.add(symbol.qual)
print(f"Verified {checked} module/export entries ({len(declarations)} distinct declarations) in the installed wheel.")
for module, reason in excluded_modules.items():
    print(f"Excluded optional module: {module}: {reason}")
