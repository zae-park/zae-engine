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
actual archives (it does not manufacture historical snapshots). The build
manifest identifies the channel, exact source commit and whether the worktree
was dirty. Dirty artifacts are not publishable.

The staging script replaces only the selected channel, rejects stale
provenance and preserves the other channel and existing archives. Run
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
historical fragments cannot be guaranteed. The archives identify source snapshots, not
confirmed PyPI releases. Pre-existing historical sites are not backfilled.

For optional external API cross-references, enable
`ZAE_DOCS_INTERSPHINX=1` during a network-enabled build. The default build uses
explicit external documentation links and requires no external inventory downloads.
