"""Verify rendered internal links, language pairs, navigation and API content."""
from __future__ import annotations

from pathlib import Path
import sys
import json
from urllib.parse import unquote, urlsplit

from bs4 import BeautifulSoup

from api_catalog import GROUPS, page_name
from module_catalog import discover, module_page, signature_name


def verify(root: Path) -> None:
    failures = []
    info = json.loads((root / "build-info.json").read_text(encoding="utf-8"))
    assert info["channel"] in ("stable", "dev") and len(info["revision"]) == 40
    examples = {
        "home.py": "index.html",
        "quickstart.py": "getting-started/quickstart.html",
        "components.py": "tutorials/components.html",
        "signal_classification.py": "tutorials/signal-classification.html",
        "segmentation.py": "tutorials/segmentation.html",
        "reconstruction.py": "tutorials/reconstruction.html",
        "conditional_vae.py": "tutorials/conditional-vae.html",
        "diffusion.py": "tutorials/diffusion.html",
        "representation.py": "tutorials/representation.html",
        "lifecycle_addon.py": "guide/addons.html",
        "resumable_training.py": "guide/migration.html",
    }
    example_root = Path(__file__).resolve().parent / "examples"
    assert {p.name for p in example_root.glob("*.py")} == set(examples), "Unmapped executable example"
    modules, exports, curated, targets = discover(Path(__file__).resolve().parents[1] / "zae_engine")
    html_files = sorted(p for p in root.rglob("*.html") if "_static" not in p.relative_to(root).parts)
    pages = {p: BeautifulSoup(p.read_text(encoding="utf-8"), "html.parser") for p in html_files}
    anchors = {path: {node["id"] for node in soup.select("[id]")} |
                     {node["name"] for node in soup.select("a[name]")} for path, soup in pages.items()}
    total = 0
    for path, soup in pages.items():
        for link in soup.select("a[href], link[href], script[src], img[src]"):
            href = link.get("href", link.get("src", ""))
            url = urlsplit(href)
            if url.scheme or url.netloc or not href or href.startswith("data:"):
                continue
            total += 1
            if url.path.startswith("/"):
                failures.append(f"{path.relative_to(root)}: nonportable absolute link {href}")
                continue
            target = (path.parent / unquote(url.path)).resolve() if url.path else path
            if target.is_dir():
                target = target / "index.html"
            if not target.is_relative_to(root) or not target.exists():
                failures.append(f"{path.relative_to(root)}: missing {href}")
                continue
            if url.fragment and target in pages:
                anchor = unquote(url.fragment)
                if anchor not in anchors[target]:
                    failures.append(f"{path.relative_to(root)}: missing anchor {href}")
    relative = {lang: {p.relative_to(root / lang) for p in pages if p.is_relative_to(root / lang)}
                for lang in ("en", "ko")}
    if relative["en"] != relative["ko"]:
        failures.append(f"Unpaired HTML pages: {relative['en'] ^ relative['ko']}")
    for lang in ("en", "ko"):
        for section in ("getting-started", "guide", "tutorials", "api", "development"):
            path = root / lang / section / "index.html"
            if path not in pages:
                failures.append(f"Missing entry point: {path}")
        for path in (p for p in pages if p.is_relative_to(root / lang)):
            soup = pages[path]
            if soup.select_one('meta[http-equiv="refresh"]'):
                continue
            if not soup.select_one(".zae-language"):
                failures.append(f"No language control: {path.relative_to(root)}")
        home = pages[root / lang / "index.html"]
        for section in ("getting-started", "guide", "tutorials", "api", "development"):
            if not home.select_one(f'header a[href="{section}/index.html"]'):
                failures.append(f"{lang}: missing top-level navigation for {section}")
        for group, _, _, entries in GROUPS:
            for module, name, kind in entries:
                path = root / lang / "api" / group / f"{page_name(name)}.html"
                if path not in pages or not pages[path].select_one(f'dt[id="{module}.{name}"]'):
                    failures.append(f"Missing API signature: {lang} {module}.{name}")
                    continue
                examples_shown = [t for t in (pre.get_text() for pre in pages[path].select("pre")) if ">>> " in t]
                if not examples_shown or any("``" in text for text in examples_shown):
                    failures.append(f"Missing or altered API example: {lang} {module}.{name}")
        # Every source module and public-name class/function declaration has a reachable target;
        # aliases and declared methods must have both legacy-fragment and signature anchors.
        for name, module in modules.items():
            path = root / lang / (module_page(name) + ".html")
            if path not in pages:
                failures.append(f"Missing module page: {lang} {name}")
                continue
            old = root / lang / (name + ".html")
            if old not in pages or not pages[old].select_one('meta[http-equiv="refresh"]'):
                failures.append(f"Missing legacy module redirect: {lang} {name}")
            elif pages[old].select_one("#zae-legacy-routes"):
                routes = json.loads(pages[old].select_one("#zae-legacy-routes").get_text())
                for key, value in routes.items():
                    target_url = urlsplit(value)
                    target_path = root / lang / target_url.path
                    if target_path not in pages or target_url.fragment not in anchors[target_path]:
                        failures.append(f"Missing legacy symbol target: {lang} {key} -> {value}")
            else:
                failures.append(f"Missing legacy module redirect: {lang} {name}")
            for alias, symbol in exports[name].items():
                if f"{name}.{alias}" not in anchors[path]:
                    failures.append(f"Missing export anchor: {lang} {name}.{alias}")
                target = targets[symbol.qual]
                anchor = signature_name(target, symbol)
                detail = root / lang / (target + ".html")
                if detail not in pages or anchor not in anchors[detail]:
                    failures.append(f"Missing declaration: {lang} {symbol.qual}")
                for method in symbol.members:
                    if f"{name}.{alias}.{method}" not in anchors[path]:
                        failures.append(f"Missing method alias: {lang} {name}.{alias}.{method}")
        for page in ("api/modules/index.html", "api/index.html", "getting-started/quickstart.html"):
            if not home.select_one(f'a[href="{page}"]'):
                failures.append(f"Missing home entry point: {lang} {page}")
            if not pages[root / "index.html"].select_one(f'a[href="{lang}/{page}"]'):
                failures.append(f"Missing root entry point: {lang} {page}")
        for filename, page in examples.items():
            blocks = pages[root / lang / page].select(".highlight-python pre")
            expected = (example_root / filename).read_text(encoding="utf-8").strip()
            if not any(block.get_text().strip() == expected for block in blocks):
                failures.append(f"Missing or different rendered Python example: {lang} {page}")
    if failures:
        raise SystemExit("\n".join(failures[:100]) + f"\n{len(failures)} documentation verification failures")
    count = sum(len(entries) for _, _, _, entries in GROUPS)
    print(f"Verified {len(pages)} HTML pages, {total} links/assets, {len(modules)} source modules, "
          f"{len(targets)} distinct class/function declarations, {sum(map(len, exports.values()))} module/export entries, "
          f"and {count} curated API pages per language.")


if __name__ == "__main__":
    verify(Path(sys.argv[1]).resolve())
