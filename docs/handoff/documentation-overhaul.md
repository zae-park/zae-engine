# Documentation overhaul — initial implementation, review pending

2026-12-26. User approved the separate documentation track. Starting dev
`d040726acaa07f45a441dd5cd5ed31e41f94a871`, focused branch
`review/docs-overhaul`. No runtime source changes; P1-02 remains next in
[CURRENT.md](CURRENT.md). Main publication is not authorized by this task.

## Design and implementation

- Kept Sphinx; changed RTD theme to PyData and authored the bilingual navigation
  and guides in MyST Markdown. Root language chooser, matching page language
  switch, visible source version/channel, five top-level sections.
- API reference has 63 curated symbols per language across seven groups. Explicit
  public imports and signatures derive from AutoAPI static source extraction
  rather than importing heavyweight or optional backends. This replaces the
  proposed import-based autosummary approach after testing: optional-import
  documentation should not depend on external clients or GPU. API coverage is
  curated, not an exhaustive inventory of every package symbol. Existing
  docstrings are in their original language. Long signatures/code get local
  scrolling. Legacy top-level API redirects preserve paths, not all old anchors.
- Paired authored pages and one source file per runnable example; guide text
  separates research task logic from Trainer and illustrates independent use.
- Strict Sphinx build with internal HTML link/anchor/asset and API signature
  checks. Numeric docstring reference markup normalized without editing runtime
  code; a single exact AutoAPI diagnostic (the preexisting utils.__init__ alias)
  is explicitly logged as informational, all other warnings fail. Browser and
  installed-wheel example checks in the documentation workflow.
- Separate docs and runtime dependency environments. Preserve main-only
  publication and the existing deployment branch; dev produces preview and
  screenshot artifacts. Version channel is not a PyPI release assertion. Optional
  Intersphinx inventory downloads are opt-in for reproducible offline builds.

## Local verification

Linux, CPython 3.12.16, Sphinx 7.4.7, PyData 0.16.1, MyST 3.0.1,
AutoAPI 3.9.0, torch 2.5.1+cpu in a separate installed-wheel environment;
runtime constraints from requirements-cpu-py311.txt. pip check passed.
Ran `python -I docs/examples/quickstart.py` (2 epochs, 6 updates, parameters
changed) and `python -I docs/examples/components.py` (normalization, shape
(2, 2), accuracy range). `python -I docs/verify_api_imports.py` verified 61
installed imports; two optional logger clients explicitly excluded. Optional
GPU, external integrations, pretrained downloads and the entire runtime test
suite were not rerun by this documentation work.

Both language Sphinx builds passed after resolving malformed legacy docstring
markup. The HTML verifier checks all rendered page links, 63 API symbols per
language, and matching page paths. The static theme template in _static is not
a rendered page and is excluded from page traversal (its referenced assets are
checked from actual pages). A browser attempt failed because the environment's
Chromium executable is missing; Playwright browser download returned 403.
Hosted CI run 51807831975 passed strict bilingual build and HTML verification.
Desktop English/Korean and English mobile sample screenshots were generated;
the mobile language switch selector timed out because the original control was
in the collapsed header. Inspection of the desktop/mobile screenshots led to a
visible header language control on both widths and removal of the redundant
source-link panel. Follow-up run 51808454607 passed the strict build, desktop and
mobile browser smoke checks (both languages), installed-wheel import checks and
both executable examples. Mobile API field-list text wraps within its container;
added direct overflow assertions for parameter description lists. Rerun hosted browser and installed-wheel checks before
accepting the documentation changes. No live Pages
publication was attempted.

## Remaining

Independent reviewer should inspect bilingual content, screenshots/navigation and
the hosted build, then approve DOC-01 through DOC-03. DOC-04 remains partial
(two executable examples); broader signal/segmentation/reconstruction and custom
architecture recipes follow validated implementation phases. DOC-05/06 remain
open. Full historical version archives, old symbol anchor redirects, external
Intersphinx inventory validation, complete API inventory, and all legacy
docstring examples are not claimed complete.
