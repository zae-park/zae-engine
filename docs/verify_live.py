"""Check the published revision and representative pages, not merely a successful push."""
import argparse
import json
import time
from urllib.parse import urljoin
from urllib.request import Request, urlopen


def fetch(url):
    request = Request(url, headers={"Cache-Control": "no-cache", "User-Agent": "zae-engine-doc-check"})
    with urlopen(request, timeout=15) as response:
        return response.read().decode("utf-8")


def verify(base, revision, channel):
    root = urljoin(base.rstrip("/") + "/", "dev/" if channel == "dev" else "")
    info = json.loads(fetch(urljoin(root, f"build-info.json?revision={revision}")))
    if (info["revision"], info["channel"], info["dirty"]) != (revision, channel, False):
        raise ValueError(f"Expected {revision}/{channel}, received {info}")
    for lang in ("en", "ko"):
        for page in ("index.html", "tutorials/signal-classification.html", "api/trainer/Trainer.html", "api/modules/index.html"):
            content = fetch(urljoin(root, f"{lang}/{page}?revision={revision}"))
            if "zae-engine" not in content or "zae-language" not in content or revision[:12] not in content:
                raise ValueError(f"Unexpected documentation content at {lang}/{page}")
    site = base.rstrip("/") + "/"
    versions = fetch(urljoin(site, f"versions/index.html?revision={revision}"))
    if "Documentation versions" not in versions:
        raise ValueError("Version archive index is missing")
    if channel == "stable":
        archive = urljoin(site, f'versions/{info["version"]}/{revision}/')
        archive_info = json.loads(fetch(urljoin(archive, "build-info.json")))
        if archive_info != info:
            raise ValueError("Historical archive provenance does not match stable publication")
        for lang in ("en", "ko"):
            if revision[:12] not in fetch(urljoin(archive, f"{lang}/index.html")):
                raise ValueError(f"Missing {lang} historical archive")
    else:
        # The established stable site's entry points must still respond.
        for path in ("index.html", "en/index.html", "ko/index.html"):
            fetch(urljoin(site, path))
    print(f"Public {channel} documentation verified: {root} ({revision})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--channel", choices=("dev", "stable"), required=True)
    parser.add_argument("--attempts", type=int, default=12)
    args = parser.parse_args()
    for attempt in range(args.attempts):
        try:
            verify(args.base, args.revision, args.channel)
            break
        except Exception as error:
            print(f"Attempt {attempt+1}/{args.attempts}: {error}", flush=True)
            if attempt + 1 == args.attempts:
                raise
            time.sleep(10)
