"""Stage a verified documentation artifact without changing the text of the other versions."""
from __future__ import annotations

import argparse
import html
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

INFO = "build-info.json"
STABLE_FILES = ("index.html", ".nojekyll", INFO, "en", "ko")
SITE_URL = "https://zae-park.github.io/zae-engine/"
MENU = Path(__file__).resolve().parent / "versions.js"
MENU_TAG = re.compile(rb'<script defer src="[./a-z]*versions\.js" data-zae-versions></script>')
SHARED_FILES = ("versions/index.html", "versions/versions.js", "versions/versions.json")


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


def version_key(version: str) -> tuple:
    """Sort 0.10.0 after 0.9.0."""
    return tuple(int(number) for number in re.findall(r"\d+", version))


def write_versions(pages: Path) -> None:
    """List one documentation per version: dev, the stable one at the root, and the archives of older versions."""
    listing = pages / "versions" / "versions.json"
    known = json.loads(listing.read_text(encoding="utf-8")) if listing.is_file() else []
    # A version can have several archives. The last one that was the stable site stands for it.
    last = {entry["version"]: entry["revision"] for entry in known if entry["channel"] != "dev"}
    archives = {}
    for path in sorted((pages / "versions").glob("*/*/build-info.json")):
        info = read_info(path.parent)
        if info["version"] not in archives or last.get(info["version"]) == info["revision"]:
            archives[info["version"]] = info["revision"]
    entries = []
    if (pages / INFO).is_file():
        stable = read_info(pages)
        archives.pop(stable["version"], None)
        entries.append(dict(version=stable["version"], channel="stable", path="", revision=stable["revision"]))
    entries += [
        dict(version=version, channel="old", path=f"versions/{version}/{revision}/", revision=revision)
        for version, revision in archives.items()
    ]
    entries.sort(key=lambda entry: version_key(entry["version"]), reverse=True)
    if (pages / "dev" / INFO).is_file():
        dev = read_info(pages / "dev")
        entries.insert(0, dict(version=dev["version"], channel="dev", path="dev/", revision=dev["revision"]))
    listing.write_text(json.dumps(entries, indent=2) + "\n", encoding="utf-8")
    shutil.copy2(MENU, listing.with_name(MENU.name))


def add_menu(pages: Path) -> None:
    """Add the version menu to all pages with a version label. Nothing else in them changes."""
    for path in pages.rglob("*.html"):
        content = path.read_bytes()
        if b'class="zae-version"' not in content or MENU_TAG.search(content):
            continue
        source = os.path.relpath(pages / "versions" / MENU.name, path.parent).replace(os.sep, "/")
        head, end, body = content.partition(b"</head>")
        path.write_bytes(head + f'<script defer src="{source}" data-zae-versions></script>'.encode() + end + body)


def check_dev_changes(pages: Path) -> None:
    """Fail if a staged dev publication changes more than dev, the shared files and the menu of other versions."""

    def git(*args, **kwargs):
        return subprocess.run(["git", *args], cwd=pages, check=True, capture_output=True, **kwargs).stdout

    fields = git("diff", "--cached", "--no-renames", "--name-status", "-z").split(b"\0")[:-1]
    changed = []
    for status, name in zip(fields[::2], fields[1::2]):
        if name.startswith(b"dev/") or name.decode() in SHARED_FILES:
            continue
        if status != b"M":
            raise ValueError(f"Dev publication changes {name.decode()} ({status.decode()})")
        changed += [b"HEAD:" + name, b":" + name]
    if not changed:
        return
    output, contents = git("cat-file", "--batch", input=b"\n".join(changed) + b"\n"), []
    while output:
        header, _, output = output.partition(b"\n")
        size = int(header.split()[2])
        contents.append(output[:size])
        output = output[size + 1 :]
    for name, old, new in zip(changed[1::2], contents[::2], contents[1::2]):
        if MENU_TAG.sub(b"", new) != MENU_TAG.sub(b"", old):
            raise ValueError(f"Dev publication changes the text of {name.decode()[1:]}")


def write_archive_index(pages: Path) -> None:
    versions = pages / "versions"
    versions.mkdir(exist_ok=True)
    rows = []
    for entry in sorted(
        versions.glob("*/*/build-info.json"),
        key=lambda path: (version_key(path.parent.parent.name), path.parent.name),
        reverse=True,
    ):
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
        '<p>Each version of the package has its own documentation. Archives also name the source commit.</p>'
        '<p>패키지 버전마다 문서가 따로 있습니다. 보관본에는 소스 커밋도 표시합니다.</p>'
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
    write_versions(pages)
    add_menu(pages)
    print(f"Staged {channel} documentation for {revision}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--pages", type=Path, required=True)
    parser.add_argument("--revision")
    parser.add_argument("--channel", choices=("dev", "stable"))
    parser.add_argument("--check-dev-changes", action="store_true", help="only check what a dev publication changes")
    args = parser.parse_args()
    if args.check_dev_changes:
        check_dev_changes(args.pages)
    elif not (args.source and args.revision and args.channel):
        parser.error("--source, --revision and --channel are required")
    else:
        stage(args.source, args.pages, args.revision, args.channel)
