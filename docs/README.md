# Documentation contributor guide

The official site uses Sphinx, MyST Markdown, PyData Sphinx Theme and static
AutoAPI extraction. The documentation dependencies are isolated from the package
runtime constraints. Guide and tutorial pages are hand-authored in
`source/en/` and `source/ko/`; add or rename corresponding pages together.
Generated API pages are built from the explicitly curated `api_catalog.py`,
not committed. Original-language docstrings are retained, with bilingual section
titles and guidance. Use the public import path; optional backends are not
imported by the site build.

## Build and preview

From the repository root, create a docs-only environment with Python 3.11+:

```bash
python -m venv .docs-venv
source .docs-venv/bin/activate
python -m pip install -r docs/requirements.txt
python docs/build_docs.py
python -m http.server 8000 --directory docs/build/html
```

On Windows activate with `.docs-venv\Scripts\activate` (PowerShell:
`.docs-venv\Scripts\Activate.ps1`). The output contains the English and Korean
sites, a language chooser, and redirects for legacy top-level API URLs. Serve
the output at any base path. The language switch keeps the equivalent page.
A development build is labeled dev; a main branch build uses `--channel stable`.
The package version is read from pyproject.toml; stable is the source channel,
not a claim that the matching PyPI wheel has already been released.

The strict build checks Sphinx warnings, language parity, all local HTML
links/assets and anchors, global navigation, selected API symbol signatures, and
rendered code examples. An exact legacy AutoAPI diagnostic for the package's
utils.__init__ import is logged as informational; other import diagnostics fail.
Numeric source references are formatted as bibliographies rather than generated
footnote targets. These formatting transforms do not change runtime code.

## Executable examples

In a separate runtime environment, install the CPU wheel per the
[current handoff](handoff/CURRENT.md). Run each file from the installed wheel,
not from source imports:

```bash
python -I docs/examples/quickstart.py
python -I docs/examples/components.py
```

Examples use locally generated data; no credentials or downloaded weights.
Pages include those exact files through literalinclude, so examples are not
duplicated across languages. Legacy docstring examples are illustrative and
are not all executable tests. Future tutorials must introduce an executable file
and run it in CI.

## Deployment

Dev and pull-request builds produce a preview artifact; publication remains
restricted to main pushes, through the existing Pages deployment branch.
The generated site must be opened and verified following an authorized release.
In particular, an Actions-token push to the publication branch may not trigger
a new live Pages build. Do not confuse a successful preview artifact with a
successful public deployment. Versioned historical archives and release-to-
PyPI mapping are future work. Existing top-level legacy API links redirect to
category indexes; old individual anchors are not guaranteed.

For optional external API cross-references, enable
`ZAE_DOCS_INTERSPHINX=1` during a network-enabled build. The default build uses
explicit external documentation links and requires no external inventory downloads.
