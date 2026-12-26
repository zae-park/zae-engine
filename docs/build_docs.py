"""Create strict bilingual builds with curated source-based API references."""
from __future__ import annotations

import argparse
import html
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import tomllib

from api_catalog import GROUPS, MEMBERS, page_name

DOCS = Path(__file__).resolve().parent
SOURCE = DOCS / "source"
LANGUAGES = ("en", "ko")


def title(text: str) -> str:
    return f"{text}\n{'=' * (2 * len(text))}\n\n"


def toctree(entries: list[str]) -> str:
    return ".. toctree::\n   :maxdepth: 1\n\n" + "".join(f"   {entry}\n" for entry in entries)


def write_api(source: Path, language: str) -> None:
    api = source / "api"
    api.mkdir()
    intro = (
        "Curated public API reference. Signatures and docstrings are extracted from source. "
        "Optional integrations are documented without importing their backends. "
        "Examples and behavior guarantees are covered separately in the user guide."
        if language == "en" else
        "선별한 공개 API 레퍼런스입니다. 시그니처와 Docstring은 소스에서 추출하며 원문을 유지합니다. "
        "선택 통합 백엔드는 import하지 않습니다. 사용 예제와 검증 범위는 사용자 가이드에서 설명합니다."
    )
    (api / "index.rst").write_text(
        title("API reference" if language == "en" else "API 레퍼런스") + intro + "\n\n"
        + toctree([f"{group}/index" for group, _, _, _ in GROUPS]), encoding="utf-8"
    )
    for group, en, ko, entries in GROUPS:
        folder = api / group
        folder.mkdir()
        (folder / "index.rst").write_text(
            title(en if language == "en" else ko) + toctree([page_name(name) for _, name, _ in entries]),
            encoding="utf-8",
        )
        for module, name, kind in entries:
            qualified = f"{module}.{name}"
            label = "Public import" if language == "en" else "공개 import"
            content = title(name) + f"{label}: ``from {module} import {name}``\n\n"
            if name == "CNNBase":
                content += (
                    "Build a 2D CNN from a block type, input/output channels, width and per-stage depths. "
                    "The dilation option is under review.\n\n"
                    if language == "en" else
                    "블록 종류, 입력/출력 채널, 폭, 단계별 깊이로 2D CNN을 구성합니다. "
                    "dilation 옵션은 검토 중입니다.\n\n"
                )
            content += f".. autoapi{kind}:: {qualified}\n"
            if name in MEMBERS:
                content += f"   :members: {MEMBERS[name]}\n"
            # Keep source extraction narrow and intentional; one symbol per page.
            (folder / f"{page_name(name)}.rst").write_text(content + "\n", encoding="utf-8")


# Preserve the old generated top-level package URLs where a relevant new
# reference exists. Old symbol fragments are not promised to be unchanged.
LEGACY = {
    "modules.html": "api/index.html",
    "zae_engine.html": "api/index.html",
    "zae_engine.trainer.html": "api/trainer/index.html",
    "zae_engine.trainer.addons.html": "api/trainer/index.html",
    "zae_engine.data.html": "api/data/index.html",
    "zae_engine.data.collate.html": "api/data/index.html",
    "zae_engine.data.dataset.html": "api/data/index.html",
    "zae_engine.models.html": "api/models/index.html",
    "zae_engine.models.builds.html": "api/models/index.html",
    "zae_engine.models.foundations.html": "api/models/index.html",
    "zae_engine.models.converter.html": "api/models/index.html",
    "zae_engine.loss.html": "api/objectives/index.html",
    "zae_engine.metrics.html": "api/objectives/index.html",
    "zae_engine.nn_night.html": "api/components/index.html",
    "zae_engine.nn_night.blocks.html": "api/components/index.html",
    "zae_engine.nn_night.layers.html": "api/components/index.html",
    "zae_engine.schedulers.html": "api/schedulers/index.html",
    "zae_engine.operation.html": "api/operations/index.html",
    "zae_engine.utils.html": "api/operations/index.html",
}


def redirects(output: Path) -> None:
    for old, new in LEGACY.items():
        # HTML link works with JS disabled.
        (output / old).write_text(
            '<!doctype html><html><head><meta charset="utf-8">'
            f'<meta http-equiv="refresh" content="0; url={html.escape(new)}">'
            f'<link rel="canonical" href="{html.escape(new)}"><title>zae-engine API</title>'
            f'</head><body><a href="{html.escape(new)}">API reference</a></body></html>',
            encoding="utf-8",
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DOCS / "build" / "html")
    parser.add_argument("--channel", choices=("stable", "dev"), default="dev")
    args = parser.parse_args()
    root = DOCS.parent
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=root, text=True))
    version = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["poetry"]["version"]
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
    with tempfile.TemporaryDirectory(prefix="zae-docs-") as temp:
        for lang in LANGUAGES:
            source = Path(temp) / lang
            shutil.copytree(SOURCE / lang, source)
            shutil.copytree(DOCS / "examples", source / "examples")
            write_api(source, lang)
            env = {**os.environ, "ZAE_DOCS_LANGUAGE": lang, "ZAE_DOCS_CHANNEL": args.channel, "ZAE_DOCS_REVISION": revision}
            subprocess.run(
                [sys.executable, "-m", "sphinx", "-W", "--keep-going", "-b", "html",
                 "-c", str(SOURCE), str(source), str(target / lang)],
                env=env,
                check=True,
            )
            redirects(target / lang)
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
