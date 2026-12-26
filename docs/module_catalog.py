"""Discover source modules and public declarations without executing package imports."""
from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path
from importlib.util import resolve_name

from api_catalog import GROUPS, page_name


@dataclass(frozen=True)
class Symbol:
    module: str
    name: str
    kind: str
    members: tuple[str, ...]
    documented: bool

    @property
    def qual(self):
        return f"{self.module}.{self.name}"


@dataclass
class Module:
    name: str
    package: bool
    tree: ast.Module
    defined: dict[str, Symbol]


def discover(root: Path):
    modules: dict[str, Module] = {}
    for path in sorted(root.rglob("*.py")):
        rel = path.relative_to(root.parent).with_suffix("")
        parts = rel.parts
        package = parts[-1] == "__init__"
        name = ".".join(parts[:-1] if package else parts)
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        objects = {}
        for node in tree.body:
            if not isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) or node.name.startswith("_"):
                continue
            kind = "class" if isinstance(node, ast.ClassDef) else "function"
            members = tuple(dict.fromkeys(
                member.name for member in getattr(node, "body", [])
                if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef))
                and (not member.name.startswith("_") or member.name == "__call__")
            )) if kind == "class" else ()
            objects[node.name] = Symbol(name, node.name, kind, members, bool(ast.get_docstring(node)))
        modules[name] = Module(name, package, tree, objects)

    # Follow actual internal re-exports in initializer order, never external imports.
    cache: dict[str, dict[str, Symbol]] = {}

    def exports(name, visiting=frozenset()):
        if name in cache:
            return cache[name]
        if name not in modules or name in visiting:
            return {}
        module = modules[name]
        result = {}
        for node in module.tree.body:
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                if node.name in module.defined:
                    result[node.name] = module.defined[node.name]
            elif module.package and isinstance(node, ast.ImportFrom):
                target = ("." * node.level) + (node.module or "")
                try:
                    target = resolve_name(target, name) if node.level else target
                except ImportError:
                    continue
                if target not in modules:
                    continue
                imported = exports(target, visiting | {name})
                for alias in node.names:
                    if alias.name == "*":
                        result.update(imported)
                    elif alias.name in imported and not (alias.asname or alias.name).startswith("_"):
                        result[alias.asname or alias.name] = imported[alias.name]
        cache[name] = result
        return result

    for name in modules:
        exports(name)

    # Include the explicit lazy logger exports without importing service clients.
    addons = "zae_engine.trainer.addons"
    web = f"{addons}.web_logger"
    for name in ("NeptuneLoggerAddon", "WandBLoggerAddon"):
        if name in modules[web].defined:
            cache[addons][name] = modules[web].defined[name]

    curated = {}
    targets = {}
    for group, _, _, entries in GROUPS:
        for module, name, _ in entries:
            symbol = cache[module].get(name)
            if symbol is None:
                raise ValueError(f"Curated public symbol missing from source inventory: {module}.{name}")
            page = f"api/{group}/{page_name(name)}"
            curated[page] = symbol
            targets.setdefault(symbol.qual, page)
    for module in modules.values():
        for symbol in module.defined.values():
            targets.setdefault(symbol.qual, "api/symbols/" + symbol.qual)
    return modules, cache, curated, targets


def module_page(name):
    return "api/modules/" + name.replace(".", "/") + "/index"


def signature_name(page, symbol):
    for group, _, _, entries in GROUPS:
        for module, name, _ in entries:
            if page == f"api/{group}/{page_name(name)}":
                return f"{module}.{name}"
    return symbol.qual
