"""Verify rendered internal links, language pairs, navigation and API content."""
from __future__ import annotations

from pathlib import Path
import sys
import json
from urllib.parse import unquote, urlsplit

from bs4 import BeautifulSoup

from api_catalog import GROUPS, page_name


def verify(root: Path) -> None:
    failures = []
    info = json.loads((root / "build-info.json").read_text(encoding="utf-8"))
    assert info["channel"] in ("stable", "dev") and len(info["revision"]) == 40
    examples = {
        "quickstart.py": "getting-started/quickstart.html",
        "components.py": "tutorials/components.html",
        "signal_classification.py": "tutorials/signal-classification.html",
        "segmentation.py": "tutorials/segmentation.html",
        "reconstruction.py": "tutorials/reconstruction.html",
        "conditional_vae.py": "tutorials/conditional-vae.html",
    }
    example_root = Path(__file__).resolve().parent / "examples"
    assert {p.name for p in example_root.glob("*.py")} == set(examples), "Unmapped executable example"
    html_files = sorted(p for p in root.rglob("*.html") if "_static" not in p.relative_to(root).parts)
    pages = {p: BeautifulSoup(p.read_text(encoding="utf-8"), "html.parser") for p in html_files}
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
                if not pages[target].find(id=anchor) and not pages[target].find("a", attrs={"name": anchor}):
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
        for filename, page in examples.items():
            blocks = pages[root / lang / page].select(".highlight-python pre")
            expected = (example_root / filename).read_text(encoding="utf-8").strip()
            if not any(block.get_text().strip() == expected for block in blocks):
                failures.append(f"Missing or different rendered Python example: {lang} {page}")
    if failures:
        raise SystemExit("\n".join(failures[:100]) + f"\n{len(failures)} documentation verification failures")
    count = sum(len(entries) for _, _, _, entries in GROUPS)
    print(f"Verified {len(pages)} HTML pages, {total} local links/assets, {count} API symbols per language.")


if __name__ == "__main__":
    verify(Path(sys.argv[1]).resolve())
