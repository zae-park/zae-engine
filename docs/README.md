# Documentation contributor guide

The official site uses Sphinx, MyST Markdown, PyData Sphinx Theme and static
AutoAPI extraction. The documentation dependencies are isolated from the package
runtime constraints. Guide and tutorial pages are hand-authored in
`source/en/` and `source/ko/`; add or rename corresponding pages together.
Generated API pages are not committed. `api_catalog.py` supplies the curated
task-oriented reference. `module_catalog.py` discovers every Python source
module, public-name top-level class/function declaration, public declared
method and package re-export through static AST inspection. Source-only and
legacy/example modules are distinguishable from the curated public API; private
names, external imports and standalone data/constants are not indexed as
callable APIs. Original-language docstrings are retained, and missing
docstrings are explicitly identified. Optional backends are not imported by
the site build. Installed-wheel checks validate import identity separately.

## Versions

Each package version has one documentation. The version in pyproject.toml is the only source for it. `build_docs.py` checks these rules.

- After a release, the first change on dev raises the version in pyproject.toml. The dev documentation then shows the next version. A version is only released from main.
- A page describes the behavior of its own version, in the present tense. Do not write "since 0.8.0" in the text.
- Mark differences with `{versionadded}`, `{versionchanged}` or `{versionremoved}` and the full version, for example 0.9.0. State what differs, not the history.
- Whatever users have to change or calculate again also belongs into `guide/migration.md`. The newest version comes first, and each minor version has a section.
- Write `@VERSION@` for the version and `@REVISION@` for the commit of the page. Use `{only} dev` and `{only} stable` where a released and an unreleased version differ, such as the pip command.
- Change English and Korean pages together.
- To correct the documentation of a released version, merge the correction to main without a new version. It replaces the stable site and becomes the archive of that version in the menu. Older versions stay as they are.

The menu on each page comes from `versions.js`. `publish_docs.py` lists the versions in `versions/versions.json`, and adds the script to all published pages, also to those of older versions. Their text does not change, which `--check-dev-changes` verifies before a dev push. A local build shows a plain label instead of the menu. `verify_browser.py` stages a site with two versions in `docs/build/site` and tests the menu there.

## Entry pages

The home page and the index pages of the sections use cards of sphinx-design. When you add a page, add a card in both languages, in addition to the hidden toctree. Cards of the API index come from `api_catalog.py`. The home page shows `examples/home.py`, which CI runs. Keep its lines below 80 characters.

## Build and preview

From the repository root, create a docs-only environment with Python 3.13 (isolated from the package runtime):

```bash
python3.13 -m venv .docs-venv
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
The version is read from pyproject.toml.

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
for example in docs/examples/*.py; do python -I "$example"; done
```

Examples use locally generated data; no credentials or downloaded weights.
Pages include those exact files through literalinclude, so examples are not
duplicated across languages. Legacy docstring examples are illustrative and
are not all executable tests. Future tutorials must introduce an executable file
and run it in CI.

## Deployment

Review branches and pull requests produce preview artifacts only. Verified dev
pushes publish to the existing Pages branch under /dev/; stable root content
is preserved. Only a main push updates the stable root and creates an immutable
archive under /versions/<metadata-version>/<full-source-sha>/. The index lists
actual archives, starting with 0.7.6. The build
manifest identifies the channel, exact source commit and whether the worktree
was dirty. Dirty artifacts are not publishable.

The staging script replaces only the selected channel, rejects stale
provenance and preserves the text of the other channel and existing archives. Run
`python docs/test_publish_docs.py` for offline staging tests. The publication
job checks the existing branch-root Pages configuration, never changes it,
pushes without force and explicitly requests a Pages build because an
Actions-token push alone does not trigger one. The live check polls for the
expected build-info.json revision and representative pages; an artifact or
branch update alone is not successful public deployment. A Pages permission
or reachability failure remains a failed publication job, not a false PASS.

Legacy Sphinx module URLs redirect to the corresponding module index. Known
class/function/method fragments redirect to the detailed API page, with a
nearest-class fallback for undocumented or removed attribute fragments. Other
historical fragments cannot be guaranteed.

For optional external API cross-references, enable
`ZAE_DOCS_INTERSPHINX=1` during a network-enabled build. The default build uses
explicit external documentation links and requires no external inventory downloads.
