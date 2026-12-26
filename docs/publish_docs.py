"""Stage a verified documentation artifact without overwriting the other channel."""
from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
import re
import shutil

INFO = "build-info.json"
STABLE_FILES = ("index.html", ".nojekyll", INFO, "en", "ko")
SITE_URL = "https://zae-park.github.io/zae-engine/"


def read_info(source: Path) -> dict:
    info = json.loads((source / INFO).read_text(encoding="utf-8"))
    if not re.fullmatch(r"[0-9a-f]{40}", info["revision"]):
        raise ValueError("Invalid source revision")
    if not re.fullmatch(r"[0-9][0-9A-Za-z.+-]*", info["version"]):
        raise ValueError("Invalid package version")
    if info["channel"] not in ("stable", "dev") or info["dirty"] is not False:
        raise ValueError("Only clean, identified stable/dev builds may be staged")
    return info


def replace(source: Path, target: Path) -> None:
    if target.is_symlink():
        raise ValueError(f"Refusing symlink destination: {target}")
    if target.is_dir():
        shutil.rmtree(target)
    elif target.exists():
        target.unlink()
    if source.is_dir():
        shutil.copytree(source, target)
    else:
        shutil.copy2(source, target)


def write_archive_index(pages: Path) -> None:
    versions = pages / "versions"
    versions.mkdir(exist_ok=True)
    rows = []
    for entry in sorted(versions.glob("*/*/build-info.json"), reverse=True):
        info = read_info(entry.parent)
        if info["channel"] != "stable" or entry.parent.name != info["revision"]:
            raise ValueError(f"Invalid historical archive: {entry.parent}")
        if entry.parent.parent.name != info["version"]:
            raise ValueError(f"Archive path does not match version: {entry.parent}")
        path = entry.parent.relative_to(versions).as_posix()
        label = f'{html.escape(info["version"])} / {info["revision"][:12]}'
        rows.append(f'<li>{label}: <a href="{path}/en/">English</a> | <a href="{path}/ko/">한국어</a></li>')
    entries = "\n".join(rows) or "<li>No versioned stable archive has been published yet. / 안정 버전 보관본 준비 중.</li>"
    (versions / "index.html").write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        '<title>zae-engine documentation versions</title>'
        '<style>body{font:16px/1.6 system-ui,sans-serif;max-width:48rem;margin:3rem auto;padding:1rem}'
        'a{color:#245bab}li{margin:.8rem 0}</style>'
        '<h1>Documentation versions / 문서 버전</h1>'
        '<p>Archives identify the package metadata version and exact source commit, not a PyPI release guarantee.</p>'
        '<p>보관본은 패키지 메타데이터 버전과 소스 커밋을 기준으로 구분합니다.</p>'
        '<p><a href="../">Stable / 안정</a> | <a href="../dev/">Dev / 개발</a></p>'
        f'<ul>{entries}</ul></html>\n',
        encoding="utf-8",
    )


def stage(source: Path, pages: Path, revision: str, channel: str) -> None:
    source, pages = source.resolve(), pages.resolve()
    if source == pages or source.is_relative_to(pages) or pages.is_relative_to(source):
        raise ValueError("Build and publication trees must be separate")
    info = read_info(source)
    if (info["revision"], info["channel"]) != (revision, channel):
        raise ValueError("Artifact revision or channel does not match the deployment request")
    if any(p.is_symlink() for p in source.rglob("*")):
        raise ValueError("Documentation artifact contains symlinks")
    if set(p.name for p in source.iterdir()) != set(STABLE_FILES):
        raise ValueError("Unexpected artifact root layout")
    for lang in ("en", "ko"):
        if not (source / lang / "index.html").is_file():
            raise ValueError(f"Missing {lang} index")
    if not pages.is_dir() or not (pages / ".git").exists():
        raise ValueError("Publication destination must be a checked-out Pages branch")
    # The established stable site must remain intact on dev publication.
    if channel == "dev":
        if not all((pages / file).exists() for file in ("index.html", "en", "ko", ".nojekyll")):
            raise ValueError("Existing stable site is missing; refusing to publish dev")
        replace(source, pages / "dev")
    else:
        archive = pages / "versions" / info["version"] / revision
        if archive.exists():
            if read_info(archive) != info:
                raise ValueError("Existing archive has conflicting provenance")
            # A repeated stable publication must not rewrite the archive.
        else:
            archive.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(source, archive)
        for name in STABLE_FILES:
            replace(source / name, pages / name)
    write_archive_index(pages)
    print(f"Staged {channel} documentation for {revision}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--pages", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--channel", choices=("dev", "stable"), required=True)
    args = parser.parse_args()
    stage(args.source, args.pages, args.revision, args.channel)
