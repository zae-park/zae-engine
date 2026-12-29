// Turns the version label of every published page, also of older versions, into a menu.
// docs/publish_docs.py copies this file to versions/ and adds it to the pages.
(() => {
  const script = document.currentScript;
  const korean = document.documentElement.lang === "ko";
  const names = korean
    ? { stable: "안정", dev: "개발", old: "이전" }
    : { stable: "stable", dev: "dev", old: "older" };

  async function start() {
    const labels = document.querySelectorAll(".zae-version");
    const response = await fetch(new URL("versions.json", script.src), { cache: "no-cache" });
    if (!labels.length || !response.ok) return;
    const versions = await response.json();
    const site = new URL("../", script.src).pathname;
    const here = decodeURI(location.pathname).slice(site.length);

    // An archive is versions/<version>/<revision>/. The stable version is at the root of the site.
    const archive = here.match(/^versions\/([^/]+)\/[^/]+\//);
    const base = archive ? archive[0] : here.startsWith("dev/") ? "dev/" : "";
    const page = here.slice(base.length);
    const current = versions.findIndex((entry) =>
      archive ? entry.channel !== "dev" && entry.version === archive[1] : entry.path === base);

    async function open(entry) {
      const root = new URL(site + entry.path, location.href);
      const target = new URL(page, root);
      let exists = false;
      try {
        exists = (await fetch(target, { method: "HEAD" })).ok;
      } catch { /* go to the start page */ }
      target.hash = location.hash;
      // Not every page exists in every version.
      location.assign(exists ? target : new URL(korean ? "ko/index.html" : "en/index.html", root));
    }

    for (const label of labels) {
      const select = document.createElement("select");
      select.className = "zae-version-select";
      select.setAttribute("aria-label", korean ? "문서 버전" : "Documentation version");
      select.title = label.title;
      // Older versions have no style for it.
      select.style.cssText = "font:inherit;font-size:.8rem;max-width:clamp(4.3rem,calc(100vw - 18rem),9.5rem);padding:.2rem .3rem;border-radius:.3rem;" +
        "color:var(--pst-color-text-base);background:var(--pst-color-surface);border:1px solid var(--pst-color-border)";
      versions.forEach((entry, i) => select.add(new Option(`${entry.version} (${names[entry.channel]})`, i)));
      select.selectedIndex = current;
      select.addEventListener("change", () => open(versions[select.value]));
      // The browser may restore the page with the last choice after going back.
      window.addEventListener("pageshow", () => { select.selectedIndex = current; });
      label.replaceWith(select);
    }
  }

  // Without the menu, the label still shows the version.
  start().catch((error) => console.warn("zae-engine versions:", error));
})();
