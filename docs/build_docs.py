"""Create strict bilingual builds with curated source-based API references."""
from __future__ import annotations

import argparse
import html
import json
import os
import posixpath
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib

from api_catalog import GROUPS, MEMBERS, page_name
from module_catalog import discover, module_page, signature_name

DOCS = Path(__file__).resolve().parent
SOURCE = DOCS / "source"
LANGUAGES = ("en", "ko")


def title(text: str) -> str:
    return f"{text}\n{'=' * (2 * len(text))}\n\n"


def toctree(entries: list[str], hidden: bool = False) -> str:
    return ".. toctree::\n   :maxdepth: 1\n" + ("   :hidden:\n" if hidden else "") + "\n" + "".join(f"   {entry}\n" for entry in entries)


def api_cards(language: str) -> str:
    """One card per group with the names in it."""
    def card(heading, link, text):
        return (f"   .. grid-item-card:: {heading}\n      :link: {link}\n      :link-type: doc\n\n      {text}\n\n")

    content = ".. grid:: 1 1 2 2\n   :gutter: 3\n   :class-container: zae-cards\n\n"
    for group, en, ko, entries in GROUPS:
        names = [name for _, name, _ in entries]
        rest = len(names) - 6
        more = "" if rest <= 0 else f" and {rest} more" if language == "en" else f" 외 {rest}개"
        content += card(en if language == "en" else ko, f"{group}/index", ", ".join(f"``{n}``" for n in names[:6]) + more)
    return content + card("Module index" if language == "en" else "전체 모듈 인덱스", "modules/index",
                          "Every module, class and function of the package" if language == "en" else
                          "패키지의 모든 모듈, 클래스, 함수")


def write_symbol(destination, symbol, anchor, language, import_module=None, existing_members=()):
    name = anchor.rsplit(".", 1)[1]
    content = title(name) + (("Public import" if language == "en" else "공개 import") if import_module else
                             ("Source import path" if language == "en" else "소스 import 경로"))
    module = import_module or symbol.module
    content += f": ``from {module} import {name}``\n\n"
    if symbol.module != module:
        content += ("Defined in " if language == "en" else "구현 모듈: ") + f"``{symbol.module}``.\n\n"
    if not symbol.documented:
        content += ("The source provides a signature but no class/function docstring. Usage and return behavior are "
                    "not independently specified.\n\n" if language == "en" else
                    "소스에 시그니처는 있으나 Docstring이 없습니다. 사용법 및 반환 동작은 별도로 검증되지 않았습니다.\n\n")
    if symbol.module.startswith("zae_engine.examples"):
        content += ("Legacy research example; not part of the six validated tutorials. External data or optional "
                    "dependencies may be required.\n\n" if language == "en" else
                    "기존 연구 예제로, 검증된 6개 튜토리얼에 포함되지 않습니다. 외부 데이터나 선택 의존성이 필요할 수 있습니다.\n\n")
    if name == "CNNBase":
        content += ("Build a 2D CNN from a block type, input/output channels, width and per-stage depths. "
                    "The dilation option is under review.\n\n" if language == "en" else
                    "블록 종류, 입력/출력 채널, 폭, 단계별 깊이로 2D CNN을 구성합니다. dilation 옵션은 검토 중입니다.\n\n")
    content += f".. autoapi{symbol.kind}:: {anchor}\n"
    members = tuple(dict.fromkeys((*symbol.members, *existing_members)))
    if members and symbol.kind == "class":
        content += f"   :members: {', '.join(members)}\n"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(content + "\n", encoding="utf-8")


def write_module_pages(source, language, modules, exports, curated, targets):
    root = source / "api/modules"
    root.mkdir(parents=True)
    intro = (
        "Browse every source module and public-name class/function declaration, including package re-exports. "
        "The listed source paths are not all stable or independently tested APIs. Private names and imported "
        "third-party objects are not listed. Existing docstrings retain their original language."
        if language == "en" else
        "소스의 전체 모듈과 공개 이름의 클래스/함수 선언 및 패키지 re-export를 탐색합니다. "
        "모든 소스 경로가 안정 API이거나 독립 검증된 것은 아닙니다. 비공개 이름과 외부 라이브러리 import는 제외합니다. "
        "기존 Docstring은 원문 언어로 유지합니다."
    )
    (root / "index.rst").write_text(title("Module index" if language == "en" else "전체 모듈 인덱스") +
        intro + f"\n\n{len(modules)} modules / {len(targets)} declarations\n\n" +
        ".. toctree::\n   :maxdepth: 4\n\n   /api/modules/zae_engine/index\n", encoding="utf-8")
    for name, module in modules.items():
        page = module_page(name)
        folder = source / page
        folder.parent.mkdir(parents=True, exist_ok=True)
        children = [child for child in modules if child.rpartition(".")[0] == name]
        content = title(name) + f".. py:module:: {name}\n\n" + (("Package" if language == "en" else "패키지") if module.package else ("Source module" if language == "en" else "소스 모듈")) + "\n\n"
        if name.startswith("zae_engine.examples"):
            content += ("Legacy research examples; these are not the validated tutorials.\n\n" if language == "en" else
                        "기존 연구 예제이며 검증된 튜토리얼과 구분됩니다.\n\n")
        if children:
            content += ("Submodules\n----------\n\n" if language == "en" else "하위 모듈\n--------------\n\n")
            content += toctree([f"{child.rsplit('.', 1)[1]} </{module_page(child)}>" for child in children]) + "\n"
        if exports[name]:
            content += ("Classes and functions\n---------------------\n\n" if language == "en" else
                        "클래스 및 함수\n----------------\n\n")
            content += ".. raw:: html\n\n"
            rows = ['<ul class="zae-module-symbols">']
            for alias, symbol in sorted(exports[name].items(), key=lambda item: item[0].lower()):
                target = targets[symbol.qual]
                href = posixpath.relpath(target + ".html", posixpath.dirname(page))
                anchor = signature_name(target, symbol)
                status = "No docstring" if language == "en" else "Docstring 없음"
                origin = "" if symbol.module == name else f" <small>{html.escape(symbol.module)}</small>"
                rows.append(f'<li id="{html.escape(name + "." + alias)}"><a href="{html.escape(href)}#{html.escape(anchor)}"><code>{html.escape(alias)}</code></a> '
                            f'<span class="zae-symbol-kind">{symbol.kind}</span>{origin}'
                            + (f' <small>{status}</small>' if not symbol.documented else ""))
                if symbol.members:
                    members = []
                    for method in symbol.members:
                        members.append(f'<li id="{html.escape(name + "." + alias + "." + method)}"><a href="{html.escape(href)}#{html.escape(anchor + "." + method)}"><code>{html.escape(method)}</code></a></li>')
                    rows.append('<details><summary>' + ("Methods" if language == "en" else "메서드") +
                                f' ({len(members)})</summary><ul>' + "".join(members) + '</ul></details>')
                rows.append('</li>')
            rows.append('</ul>')
            content += "\n".join("   " + row for row in rows) + "\n\n"
        else:
            content += ("No public-name class or function declarations in this module.\n\n" if language == "en" else
                        "이 모듈에 공개 이름의 클래스/함수 선언은 없습니다.\n\n")
        additional = [targets[s.qual] for s in module.defined.values() if targets[s.qual] not in curated]
        if additional:
            content += ".. toctree::\n   :hidden:\n   :maxdepth: 1\n\n" + "".join(f"   /{target}\n" for target in additional)
        folder.with_suffix(".rst").write_text(content, encoding="utf-8")
    for module in modules.values():
        for symbol in module.defined.values():
            target = targets[symbol.qual]
            if target not in curated:
                write_symbol(source / (target + ".rst"), symbol, symbol.qual, language)


def write_api(source: Path, language: str, inventory) -> None:
    modules, exports, curated, targets = inventory
    api = source / "api"
    api.mkdir()
    intro = (
        "Find curated APIs by task, or browse the complete source module index with signatures, "
        "parameters, return values and methods where specified in the source."
        if language == "en" else
        "용도별 주요 API를 찾거나 전체 소스 모듈 인덱스에서 시그니처, 매개변수, 반환값, 메서드를 확인하세요. "
        "기존 Docstring의 명세 범위를 그대로 표시합니다."
    )
    (api / "index.rst").write_text(
        title("API reference" if language == "en" else "API 레퍼런스") + intro + "\n\n"
        + api_cards(language) + toctree(["modules/index", *[f"{group}/index" for group, _, _, _ in GROUPS]], hidden=True),
        encoding="utf-8",
    )
    for group, en, ko, entries in GROUPS:
        folder = api / group
        folder.mkdir()
        (folder / "index.rst").write_text(
            title(en if language == "en" else ko) + toctree([page_name(name) for _, name, _ in entries]),
            encoding="utf-8",
        )
        for module, name, _ in entries:
            page = f"api/{group}/{page_name(name)}"
            # Extend the curated pages with every declared public method of that class.
            write_symbol(source / (page + ".rst"), curated[page], f"{module}.{name}", language, module,
                         tuple(MEMBERS.get(name, "").split(", ")) if name in MEMBERS else ())
    write_module_pages(source, language, modules, exports, curated, targets)


def redirects(output: Path, inventory) -> None:
    modules, exports, _, targets = inventory
    routes = {}
    for name, entries in exports.items():
        for alias, symbol in entries.items():
            path = targets[symbol.qual]
            anchor = signature_name(path, symbol)
            routes[f"{name}.{alias}"] = f"{path}.html#{anchor}"
            for method in symbol.members:
                routes[f"{name}.{alias}.{method}"] = f"{path}.html#{anchor}.{method}"
    redirects = {"modules.html": ("api/modules/index.html", {})}
    for name in modules:
        redirects[f"{name}.html"] = (module_page(name) + ".html", {
            key: value for key, value in routes.items() if key.startswith(name + ".")
        })
    for old, (new, anchors) in redirects.items():
        # Historical Sphinx pages grouped definitions by package, often using
        # implementation-qualified fragments. Resolve the exact declaration or
        # the nearest documented class (e.g. for a removed attribute anchor).
        data = json.dumps(anchors, ensure_ascii=True, separators=(",", ":"))
        script = (
            "const routes=JSON.parse(document.getElementById('zae-legacy-routes').textContent);"
            "let key=location.hash.slice(1);try{key=decodeURIComponent(key)}catch{};"
            "let match=key;while(match&&!Object.hasOwn(routes,match)){"
            "const cut=match.lastIndexOf('.');match=cut<0?'':match.slice(0,cut)};"
            f"location.replace(match?routes[match]:{json.dumps(new)}+location.hash);"
        )
        (output / old).write_text(
            '<!doctype html><html><head><meta charset="utf-8">'
            f'<noscript><meta http-equiv="refresh" content="0; url={html.escape(new)}"></noscript>'
            f'<link rel="canonical" href="{html.escape(new)}"><title>zae-engine API</title>'
            f'<script type="application/json" id="zae-legacy-routes">{data}</script>'
            f'<script>{script}</script>'
            f'</head><body><a href="{html.escape(new)}">API reference</a></body></html>',
            encoding="utf-8",
        )


def check_versions(version: str) -> None:
    """Keep the authored pages to the rules for versions in docs/README.md."""
    def key(text):
        return tuple(int(number) for number in text.split("."))

    failures = []
    for path in sorted(SOURCE.rglob("*.md")):
        name = path.relative_to(SOURCE).as_posix()
        text = path.read_text(encoding="utf-8")
        for directive, since in re.findall(r"^`{3,}\{(version\w+|deprecated)\} *(\S*)", text, re.M):
            if not re.fullmatch(r"\d+\.\d+\.\d+", since) or key(since) > key(version):
                failures.append(f"{name}: {directive} {since!r} does not fit version {version}")
        if name.endswith("guide/migration.md"):
            sections = re.findall(r"^## .*?(\d+\.\d+)\.\d+[^\d\n]*$", text, re.M)
            if not sections or sections[0] != ".".join(version.split(".")[:2]):
                failures.append(f"{name}: the first section has to describe the upgrade to {version}")
            continue
        for number, line in enumerate(text.split("\n"), 1):
            if not re.match(r"`{3,}\{(version\w+|deprecated)\}", line) and re.search(r"(?<![\d.])0\.\d+\.\d+(?![\d.]*\d)", line):
                failures.append(f"{name}:{number}: write @VERSION@ or a versionadded/versionchanged note")
    if failures:
        raise SystemExit("\n".join(failures))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DOCS / "build" / "html")
    parser.add_argument("--channel", choices=("stable", "dev"), default="dev")
    args = parser.parse_args()
    root = DOCS.parent
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=root, text=True))
    version = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["poetry"]["version"]
    check_versions(version)
    info = dict(version=version, revision=revision, channel=args.channel, dirty=dirty)
    target = args.output.resolve()
    # Refuse arbitrary existing output outside the documentation build directory.
    build_root = (DOCS / "build").resolve()
    if not target.is_relative_to(build_root):
        parser.error("--output must be inside docs/build")
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)
    en_pages = {p.relative_to(SOURCE / "en") for p in (SOURCE / "en").rglob("*.md")}
    ko_pages = {p.relative_to(SOURCE / "ko") for p in (SOURCE / "ko").rglob("*.md")}
    if en_pages != ko_pages:
        raise SystemExit(f"Unpaired translations: {en_pages ^ ko_pages}")
    inventory = discover(root / "zae_engine")
    with tempfile.TemporaryDirectory(prefix="zae-docs-") as temp:
        for lang in LANGUAGES:
            source = Path(temp) / lang
            shutil.copytree(SOURCE / lang, source)
            shutil.copytree(DOCS / "examples", source / "examples")
            shutil.copytree(SOURCE / "images", source / "images")
            write_api(source, lang, inventory)
            env = {**os.environ, "ZAE_DOCS_LANGUAGE": lang, "ZAE_DOCS_CHANNEL": args.channel, "ZAE_DOCS_REVISION": revision}
            subprocess.run(
                [sys.executable, "-m", "sphinx", "-W", "--keep-going", "-b", "html",
                 "-t", args.channel, "-c", str(SOURCE), str(source), str(target / lang)],
                env=env,
                check=True,
            )
            redirects(target / lang, inventory)
    landing = (DOCS / "index.html").read_text(encoding="utf-8")
    channel = "DEV / 개발" if args.channel == "dev" else "Stable / 안정"
    status = " (local changes)" if dirty else ""
    landing = landing.replace("<!-- build-info -->", f"<p>{html.escape(version)} / {channel} / <code>{revision[:12]}</code>{status}</p>")
    (target / "index.html").write_text(landing, encoding="utf-8")
    (target / "build-info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    (target / ".nojekyll").touch()
    subprocess.run([sys.executable, str(DOCS / "verify_docs.py"), str(target)], check=True)


if __name__ == "__main__":
    main()
