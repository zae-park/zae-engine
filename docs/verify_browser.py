"""Hosted CI browser smoke test for navigation, language controls and overflow."""
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import json
import shutil
import threading

from playwright.sync_api import sync_playwright

from publish_docs import INFO, stage

DOCS = Path(__file__).resolve().parent
OLD = "0.0.1"


def publish_two_versions(pages):
    """Stage the build as usual, next to an older version that misses a page."""
    build, old = DOCS / "build" / "html", DOCS / "build" / "old"
    for path in (pages, old):
        shutil.rmtree(path, ignore_errors=True)
    (pages / ".git").mkdir(parents=True)
    shutil.copytree(build, old)
    info = json.loads((build / INFO).read_text(encoding="utf-8"))
    (old / INFO).write_text(json.dumps({**info, "version": OLD, "revision": "0" * 40, "channel": "stable"}))
    (old / "ko" / "guide" / "models.html").unlink()
    stage(old, pages, "0" * 40, "stable")
    stage(build, pages, info["revision"], info["channel"])
    return info


def check_version_menu(browser, server_root):
    info = publish_two_versions(DOCS / "build" / "site")
    site = f"{server_root}/site/"
    home = "dev/" if info["channel"] == "dev" else ""
    names = {"en": {"dev": "dev", "stable": "stable"}, "ko": {"dev": "개발", "stable": "안정"}}
    for width in (1440, 390, 360):
        page = browser.new_page(viewport={"width": width, "height": 844})
        page.route("**/*", lambda route: route.continue_() if route.request.url.startswith(site) else route.abort())
        for lang in ("en", "ko"):
            menu = page.locator("header .zae-version-select:visible")
            page.goto(f"{site}{home}{lang}/guide/trainer.html#progress-and-scheduling" if lang == "en" else
                      f"{site}{home}{lang}/guide/trainer.html")
            label = f"{info['version']} ({names[lang][info['channel']]})"
            assert menu.locator("option:checked").inner_text() == label
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), (width, lang, "version menu")
            page.screenshot(path=str(DOCS / "build" / "qa" / f"{width}-{lang}-version-menu.png"))
            older = next(text for text in menu.locator("option").all_inner_texts() if text.startswith(OLD))
            menu.select_option(label=older)
            # The same page of the other version, or its start page.
            page.wait_for_url(lambda url: "/dev/" not in url and url != f"{site}{home}{lang}/guide/trainer.html"
                              and f"{lang}/guide/trainer.html" in url)
            assert menu.locator("option:checked").inner_text() == older
            menu.select_option(label=label)
            page.wait_for_url(f"{site}{home}{lang}/guide/trainer.html*")
        page.goto(f"{site}{home}ko/guide/models.html")
        menu.select_option(label=older)
        page.wait_for_url("**/ko/index.html")
        assert menu.locator("option:checked").inner_text() == older
        page.close()


def main():
    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(SimpleHTTPRequestHandler, directory=DOCS / "build"))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_port}/html"
    screenshots = DOCS / "build" / "qa"
    screenshots.mkdir(parents=True, exist_ok=True)
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch()
            for width, height in ((1440, 900), (390, 844)):
                page = browser.new_page(viewport={"width": width, "height": height}, has_touch=width < 600, is_mobile=width < 600, device_scale_factor=1)
                page.route("**/*", lambda route: route.continue_() if route.request.url.startswith(base + "/") else route.abort())
                # The start page opens the language of the browser. Without scripts it offers both.
                for locale, lang in (("ko-KR", "ko"), ("de-DE", "en")):
                    visitor = browser.new_page(locale=locale)
                    visitor.goto(f"{base}/index.html")
                    visitor.wait_for_url(f"**/{lang}/index.html")
                    visitor.close()
                plain = browser.new_page(viewport={"width": width, "height": height}, java_script_enabled=False)
                plain.goto(f"{base}/index.html")
                assert plain.locator("a[href='ko/index.html']").is_visible()
                plain.screenshot(path=str(screenshots / f"{width}-root-index.html.png"))
                plain.close()
                for lang in ("en", "ko"):
                    for path in ("index.html", "guide/index.html", "tutorials/index.html", "api/index.html",
                                 "getting-started/quickstart.html", "tutorials/signal-classification.html",
                                 "tutorials/segmentation.html", "tutorials/reconstruction.html",
                                 "tutorials/conditional-vae.html", "api/modules/index.html",
                                 "api/modules/zae_engine/models/builds/index.html",
                                 "api/symbols/zae_engine.nn_night.layers.position_encoding.RotaryPositionalEncoding.html",
                                 "api/trainer/Trainer.html"):
                        page.goto(f"{base}/{lang}/{path}", wait_until="networkidle")
                        assert page.locator("article h1").count() == 1
                        # Long code/signatures may scroll inside their container, not the entire page.
                        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth + 2"), (width, lang, path)
                        assert page.locator("article dl.field-list, article dl.field-list > dd").evaluate_all(
                            "(els) => els.every(e => e.scrollWidth <= e.clientWidth + 2 && e.getBoundingClientRect().right <= innerWidth + 2)"
                        ), (width, lang, path, "API field list overflow")
                        page.screenshot(path=str(screenshots / f"{width}-{lang}-{path.replace('/', '-')}.png"))
                    page.goto(f"{base}/{lang}/index.html", wait_until="networkidle")
                    page.locator(".zae-links a[href='api/modules/index.html']").click()
                    page.wait_for_url(f"**/{lang}/api/modules/index.html")
                    page.goto(f"{base}/{lang}/api/modules/zae_engine/models/builds/index.html", wait_until="networkidle")
                    page.locator('.zae-module-symbols > li[id="zae_engine.models.builds.CNNBase"] > a').click()
                    page.wait_for_url(f"**/{lang}/api/models/CNNBase.html*")
                    page.goto(f"{base}/{lang}/zae_engine.models.builds.html#zae_engine.models.builds.cnn.CNNBase")
                    page.wait_for_url(f"**/{lang}/api/models/CNNBase.html#zae_engine.models.CNNBase")
                    page.goto(f"{base}/{lang}/api/trainer/Trainer.html", wait_until="networkidle")
                    switch = page.locator("header .zae-language:visible")
                    switch.click()
                    other = "ko" if lang == "en" else "en"
                    page.wait_for_url(f"**/{other}/api/trainer/Trainer.html")
                page.close()
            check_version_menu(browser, base.removesuffix("/html"))
            browser.close()
        print("Browser checks passed: desktop/mobile, both languages, version menu, home, tutorials, API, nested language switch, subpath serving.")
    finally:
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()
