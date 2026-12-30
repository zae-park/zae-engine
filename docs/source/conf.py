"""Shared Sphinx configuration for the English and Korean documentation."""
import os
import logging
import re
from pathlib import Path
import tomllib

DOCS = Path(__file__).resolve().parents[1]
ROOT = DOCS.parent
project = "zae-engine"
author = "zae-park"
copyright = "2024–2026, zae-park"
release = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["poetry"]["version"]
version = release
language = os.environ.get("ZAE_DOCS_LANGUAGE", "en")
channel = os.environ.get("ZAE_DOCS_CHANNEL", "dev")

extensions = [
    "myst_parser",
    "sphinx_design",
    "autoapi.extension",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
    "sphinx.ext.intersphinx",
    "sphinx.ext.githubpages",
]
source_suffix = {".md": "markdown", ".rst": "restructuredtext"}
root_doc = "index"
myst_enable_extensions = ["colon_fence", "dollarmath", "deflist"]
myst_heading_anchors = 3

# Static extraction: no PyTorch, optional service clients, or model weights are
# imported by the documentation builder. Runtime examples use a separate env.
autoapi_dirs = [str(ROOT / "zae_engine")]
autoapi_generate_api_docs = False
autoapi_options = ["members", "undoc-members", "show-inheritance", "imported-members"]
autoapi_python_class_content = "class"
napoleon_use_ivar = True
napoleon_custom_sections = ["Methods"]  # prose method summaries; actual signatures come from AutoAPI

# The existing package initializer binds utils.__init__ on import. It is not a
# documented API object and AutoAPI cannot resolve it statically. Allow ONLY
# that exact legacy diagnostic, preserving every other warning as an error.
class _LegacyAliasFilter(logging.Filter):
    def filter(self, record):
        if record.getMessage() == "Cannot resolve import of zae_engine.utils.__init__ in zae_engine":
            record.levelno = logging.INFO
            record.levelname = "INFO"
        return True


def _normalize_reference_markup(app, what, name, obj, options, lines):
    """Preserve legacy numeric references as plain numbered bibliographies."""
    if any("Applies forward diffusion by adding noise to the input data at a random timestep." in line for line in lines):
        # Preserve the legacy Returns contents as one paragraph rather than
        # a malformed nested RST list.
        for i, line in enumerate(lines):
            if line.strip() == "Contains:":
                end = i + 1
                while end < len(lines) and lines[end].lstrip().startswith("- "):
                    end += 1
                if end > i + 1:
                    indent = line[:len(line) - len(line.lstrip())]
                    items = "; ".join(item.strip()[2:].rstrip(".") for item in lines[i + 1:end])
                    lines[i:end] = [indent + "Contains: " + items + "."]
                break
    in_example = False
    for i, line in enumerate(lines):
        # Leave examples and their output as they are.
        in_example = line.lstrip().startswith(">>>") or (in_example and bool(line.strip()))
        if in_example:
            continue
        line = re.sub(r"^(\s*)\.\. \[(\d+)\]\s*", r"\1\2. ", line)
        line = re.sub(r"\[(\d+)\]_", r"[\1]", line)
        # Preserve method synopsis text literally, including *args / **kwargs.
        if re.fullmatch(r"[A-Za-z_]\w*\(.*\)(?:\s*->[^:]+)?[: ]*", line):
            line = f"``{line}``"
        line = line.replace("'*.zae'", "``*.zae``").replace("`RunList`s", "``RunList`` objects")
        lines[i] = line


def _insert_version(app, docname, source):
    """Fill in the version and commit that a page describes."""
    revision = os.environ.get("ZAE_DOCS_REVISION", "dev")
    source[0] = source[0].replace("@VERSION@", release).replace("@REVISION@", revision)


# The theme has no Korean texts.
KOREAN = {
    "On this page": "이 페이지에서",
    "Section Navigation": "이 섹션의 문서",
    "Collapse Sidebar": "사이드바 접기",
    "Expand Sidebar": "사이드바 펼치기",
    "Skip to main content": "본문으로 건너뛰기",
    "Back to top": "맨 위로",
    "Color mode": "화면 색상",
    "Light": "밝게",
    "Dark": "어둡게",
    "System Settings": "시스템 설정",
    "Site navigation": "전체 메뉴",
    "Breadcrumb": "현재 위치",
    "Home": "홈",
}


def _translate_theme(app, config):
    if config.language == "ko":
        from babel.messages.catalog import Catalog
        from babel.messages.mofile import write_mo

        catalog = Catalog(locale="ko")
        for text, translation in KOREAN.items():
            catalog.add(text, translation)
        folder = Path(app.srcdir).parent / "locale" / "ko" / "LC_MESSAGES"
        folder.mkdir(parents=True, exist_ok=True)
        with open(folder / "sphinx.mo", "wb") as file:
            write_mo(file, catalog)
        app.add_message_catalog("sphinx", str(folder.parents[1]))


def setup(app):
    app.connect("config-inited", _translate_theme)
    app.connect("source-read", _insert_version)
    logging.getLogger("sphinx.autoapi._mapper").addFilter(_LegacyAliasFilter())
    app.connect("autodoc-process-docstring", _normalize_reference_markup, priority=100)


# Explicit external links work offline. Opt in to inventory downloads locally.
if os.environ.get("ZAE_DOCS_INTERSPHINX") == "1":
    intersphinx_mapping = {
        "python": ("https://docs.python.org/3", None),
        "torch": ("https://docs.pytorch.org/docs/stable/", None),
        "numpy": ("https://numpy.org/doc/stable/", None),
    }

templates_path = ["_templates"]
html_static_path = ["_static"]
html_favicon = "_static/zaevicon.ico"
html_theme = "pydata_sphinx_theme"
html_title = f"{project} {release} ({channel})"
html_theme_options = {
    "navbar_start": ["navbar-logo", "version-label", "language-switch"],
    "navbar_center": ["navbar-nav"],
    "navbar_end": ["theme-switcher", "navbar-icon-links"],
    "navbar_persistent": ["search-button"],
    "header_links_before_dropdown": 5,
    "show_nav_level": 1,
    "show_toc_level": 2,
    "navigation_with_keys": True,
    "icon_links": [
        {"name": "GitHub", "url": "https://github.com/zae-park/zae-engine", "icon": "fa-brands fa-github"},
        {"name": "PyPI", "url": "https://pypi.org/project/zae-engine/", "icon": "fa-solid fa-box"},
    ],
    "logo": {"text": project},
}
html_show_sourcelink = False
html_sidebars = {"index": []}
html_theme_options["secondary_sidebar_items"] = {"**": ["page-toc", "edit-this-page"], "index": []}
html_css_files = ["zae.css"]
html_context = {
    "doc_language": language,
    "other_language": "ko" if language == "en" else "en",
    "doc_channel": channel,
    "doc_revision": os.environ.get("ZAE_DOCS_REVISION", "unknown"),
    "ga_measurement_id": os.getenv("GA_MEASUREMENT_ID"),
}
