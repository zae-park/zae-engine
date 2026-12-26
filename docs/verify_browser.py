"""Hosted CI browser smoke test for navigation, language controls and overflow."""
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import threading

from playwright.sync_api import sync_playwright

DOCS = Path(__file__).resolve().parent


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
                page.goto(f"{base}/index.html", wait_until="networkidle")
                assert page.evaluate("document.documentElement.scrollWidth <= innerWidth + 2")
                page.screenshot(path=str(screenshots / f"{width}-root-index.html.png"))
                for lang in ("en", "ko"):
                    for path in ("index.html", "getting-started/quickstart.html", "tutorials/signal-classification.html",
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
                    page.locator(".zae-home-actions a[href='api/modules/index.html']").click()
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
            browser.close()
        print("Browser checks passed: desktop/mobile, both languages, home, tutorials, API, nested language switch, subpath serving.")
    finally:
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()
