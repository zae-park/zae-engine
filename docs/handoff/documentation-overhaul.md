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


## Completion pass — 2026-12-26

Starting dev: `2e4d7f07bfc07104e518d56c709558a3c0506484`. Focused branch
`review/docs-completion`. P1-02 remains independent and main is not authorized.
The previous documentation workflow passed strict bilingual HTML and browser,
installed-wheel import and example checks; dev CPU unittest and build passed.

- DOC-01–03: reviewed the existing bilingual navigation, AutoAPI selection and
  desktop/mobile language-switch and overflow checks. Expanded exact code block
  parity checks to all six runnable examples and browser checks to new tutorials
  plus a nested mount path.
- DOC-04: added four bilingual tutorials and source scripts: 1D signal
  classification, binary segmentation, noisy-input reconstruction, conditional
  VAE. Each script is tested from the installed package and uses generated
  CPU data only. Existing quickstart and components remain.
- DOC-05: verified the current architecture contracts, including fresh 1D
  converted layers, sigmoid U-Net probabilities, four-stage AutoEncoder,
  conditional VAE output tuple and a research-defined loss. Do not imply
  transfer of pretrained weights, arbitrary-depth support, export parity,
  diffusion or contrastive features. Future validated recipes remain tied to
  Phases 2–4.
- DOC-06: artifact provenance records version, full commit, channel and dirty
  marker. DEV publication replaces only docs-branch /dev and the versions
  index; stable main publication replaces only stable root content and archives
  source-identifiable snapshots under /versions/<version>/<commit>. Main
  publication is not exercised in this task. Existing stable source is preserved;
  no fabricated past-release archives. Workflow explicitly requests a branch
  Pages build and checks the live revision manifest, language pages and archive
  index. A successful artifact alone is not a public deployment PASS.

Local verification on CPython 3.12 with the existing isolated documentation
environment and installed-wheel torch 2.5.1+cpu: all six scripts passed when
run via `python -I docs/examples/<file>.py` with OMP_NUM_THREADS=1 and HF_HUB_OFFLINE=1.
Signal classification: eight optimizer updates, held-out accuracy 1.0; binary
segmentation: six updates, foreground IoU 0.333; reconstruction: six updates,
input MSE 0.02747, output MSE 0.12503 (not better than identity baseline; explicitly
a smoke test); conditional VAE: valid outputs, gradient and missing-condition
rejection. No clinical, model-performance or pretrained claims.

Both Sphinx builds passed after correcting a nonconsecutive Markdown heading.
HTML validation: 221 pages, 17,885 local links/assets, 63 symbols per language;
six exact source examples rendered per language. Offline publication staging
tests: 3 passed, covering DEV replacement and stable preservation, immutable
same-version/multiple-commit archives and rejecting invalid provenance.
Hosted build/browser/live verification results are authoritative in the
repository Actions workflow for the source commit. Local network access is
not used as substitute for hosted public-site verification. GPU, online clients,
pretrained weights and main release remain excluded.


## Full module index and stable publication — 2026-12-26

Starting dev `929ab4de605735cd7659087561051cb9d7b48bd2`, main
`69422c506bd58e7a9908affa9023bfa4f4858eb4`. User explicitly approved
promotion of Phase 0 and P1-01 to main together with the new stable
documentation. Approval does not clear P1-02 or the Phase 1 exit, or authorize
a new PyPI version. Both branches have package metadata 0.7.6; the release
workflow checks before/after metadata before installing release tools.

Retained the curated 63 API pages and generated a source-derived full module
tree with 73 modules, 121 distinct public-name class/function declarations and
291 export/declaration entries per language. Declared public methods are
included, and legacy package URLs route known symbol fragments to detailed
pages. Private names, external imports and standalone data/constants are
outside the callable inventory. A missing docstring is flagged rather than
inventing a behavioral guarantee. Legacy and optional integrations are
documented as source, not certified runnable. The homepage includes
quickstart, full module index, API categories and direct language-specific
navigation.

Local CPU installed wheel: 111 distinct declarations, 279 module/export
entries checked for import identity. Explicit exclusions are DDPM research
example (torchvision), word embedding (gensim) and web loggers (external
clients); no GPU, download or service validation. Strict Sphinx required
format-only normalization of one malformed existing DDPM Returns list.
All package source behavior is unchanged by this documentation work.
Hosted strict build, HTML anchors, browser navigation and example checks plus
full CPU CI are required before promotion. Stable publication must verify
the exact source revision and archive; prior DEV publication is preserved.
