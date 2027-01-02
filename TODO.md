# Development roadmap

Baseline: 2026-12-21, main `f79eb3c6721cd78b454d74b5ee738dfe43780553` (package 0.7.6). Initial review was static. See the [local CPU test report](docs/handoff/HISTORY.md) for subsequent validation. See [CI history](docs/handoff/CI.md) for failure analysis and follow-up.

## Goal
Composable PyTorch research implementations with paper-based defaults, customizable builders and independent modules, and validated deployment artifacts. ONNX/TFLite support is a goal, not an existing guarantee.

## Phase 0 — Baseline recovery (PASS — approved 2026-12-22)
- [x] Compare 24 remote branches against main; identify unmerged work.
- [x] Review existing issues #181 (AddOnMerger), #100 (documentation) and selected core implementations.
- [x] Inventory all TODO/FIXME/unfinished code and existing PRs.
- [x] Review feat/trainer changes against current main; recover selectively, not by blind merge.
- [x] Audit packaging, optional imports, lockfile and CPU/CUDA dependencies; verify clean wheel install.
- [x] Establish reproducible test baseline, supported Python/PyTorch matrix, CI and coverage (historical #109 target 80%).
- [x] Establish AGENTS.md, contribution and review conventions.
Verified on dev e09b243. Both CPU runners passed 392 tests. Coverage was 76.93% on Ubuntu and 77.22% on Windows. See the [verification report and open items](docs/handoff/CI.md). Independent review accepted the CPU baseline and hosted CI on e09b243 and 9f630cc; user approved proceeding on 2026-12-22. GPU, excluded integrations and production Pages remain unverified. See [review](docs/handoff/phase-0-review.md).

## Security Track — priority gate (in progress 2026-12-26)

[Security design and acceptance criteria](docs/design/security.md). Baseline 0ae4627; 183 Dependabot records, 121 package/title combinations. The hold of main and PyPI ended when the user approved the releases from 0.8.0 on (the P1-02 hold was released on 2026-12-26); prior Phase 0/P1-01 approvals are preserved.
- [x] SEC-01 Inventory, group advisories, assess code paths and scope.
- [x] SEC-02 Resolve dependencies, refresh CPU/CI pins, approve Python >=3.11.5 support, verify hosted Linux/Windows.
- [x] SEC-03 Minimal safe checkpoint, image I/O and BERT boundaries; focused tests and bilingual notes. Independent review pending.
- [ ] SEC-04 Continuous audit and release gate. Baseline dev CI passed; the unpatched Pillow advisory has a maintainer-approved exception through 2027-01-25. Follow-up SEC-R04/R05 expands metadata-derived audit scope and gates releases; hosted verification pending.
- [ ] SEC-05 Independent review, authorized main deployment and re-scan; separate PyPI decision. Follow-up SEC-R01/R02 fixes checkpoint round-trip and Boolean opt-in; SEC-R03 corrects Python support metadata. Re-review before security exit.

## Phase 1 — Trainer and Add-on (P1-01 PASS — approved 2026-12-26)

Specification: [Phase 1 design](docs/design/phase-1.md), related #181.
- [x] P1-01 Core execution contract and scheduler/progress semantics. R01–R05 independently accepted and user-approved. [Review](docs/handoff/p1-01-review.md).
- [x] P1-02 Typed Add-on contract and lifecycle. Merged to dev on 2026-12-26. Self-review found four defects, fixed on feat/p1-03-addon-merger.
- [x] P1-03 AddOnMerger, deterministic composition and conflict validation. Merged to dev on 2026-12-26 at the user's request, without independent review.
- [x] P1-04 Precision policy (FP32/FP16/BF16, clipping, overflow). Merged to dev on 2026-12-26 without independent review. CUDA tests passed on one RTX 3070.
- [x] P1-05 Execution strategy (CPU Gloo, CUDA DDP, rank-aware metrics). Merged to dev on 2026-12-27 and tested with two processes on the CPU and on one shared GPU. An independent review found 24 problems, which were fixed and merged on 2026-12-27. Passed on two GPUs with NCCL on 2026-12-27.
- [x] P1-06 Versioned checkpoint and epoch-boundary resume. Merged to dev with per-rank state and independently reviewed on 2026-12-27. Resume passed on two GPUs.
- [x] P1-07 Safe SignalHandler and logger (WandB only, Neptune removed); offline mock tests. Merged to dev with coordinated stops and independently reviewed on 2026-12-27.
- [x] P1-08 Integration, compatibility, documentation and exit review. Single-process combinations and combinations with two processes are on dev. Independent review and two-GPU evidence are complete.
Gate: installed-wheel CPU CI, coverage >=75% with 80% target, combination/resume tests and actual GPU evidence; GPU unavailable means pending, not full PASS. The criteria were met on 2026-12-27, and the user asked to end the phase with 0.8.0. Not tested: bf16 on two GPUs, more than two GPUs, several machines and the W&B service.

## Phase 2 — Model architecture
Started on 2026-12-27 at the user's request, before the Phase 1 exit.
- [x] Document Foundation/Builder/Block/Layer contracts and paper defaults; verify pretrained compatibility. Merged to dev. Known differences from papers are in guide/architectures.
- [x] Fix CNNBase dilation and custom block contracts. Merged to dev on 2026-12-27.
- [x] Remove AutoEncoder fixed channel assumptions; explicit feature outputs; evaluate HookManager separately. Merged to dev on 2026-12-27. HookManager is not needed, because encode returns the features.
- [x] DimConverter: explicit structure-only and opt-in weight reduction/inflation/custom policies, unsupported-op reporting and shape tests. Merged to dev and independently reviewed on 2026-12-28. The review fixes were merged on the same day.
- [x] Options that follow papers: last activation of AutoEncoder, placement and reduction of SE and CBAM, u2net. Merged to dev and independently reviewed on 2026-12-28. The review fixes were merged on the same day.
Gate: representative model construction, forward and customization tests; no implied semantic equivalence across dimensions.

### PyTorch 2 features
The package already requires PyTorch 2 (>=2.13,<3). These features of PyTorch 2 have no official support yet.
- [x] torch.compile: files use the names of the original model, and training resumes with or without compilation. Tested on CPU with add-ons, two processes and the default backend. Not tested on CUDA.
- [x] Scaled dot product attention in the transformer models, for training and for inference with a mask, and a causal option that permits flash attention. Same results up to rounding, same weights. Not tested on CUDA.
- [x] FSDP2 for models that do not fit on one GPU, as strategy="fsdp" of MultiGPUAddon. Same results as DDP up to rounding, same files. Tested with two CPU processes. Not tested on CUDA.
Gate: same results as without the feature within a documented tolerance, and checkpoints that load both ways.

## Phase 3 — Deployment bridge
- [x] Model artifact and input/output/preprocessing contract. The ONNX file is the artifact: named inputs and outputs with shapes, and preprocessing as metadata.
- [x] ONNX export and runtime parity for ResNet, UNet and 1D CNN. `export_onnx` checks every file with ONNX Runtime; tolerances and results are in guide/deployment. CPU only.
- [x] Evaluate TFLite conversion route and operator coverage; validate output parity. Decision: no dependency or function of our own. onnx2tf converts files of `export_onnx`; the recipe is in guide/deployment and the comparison in the handoff.
Gate: actual exported artifacts, documented tolerances and runtime results.

## Phase 4 — Research methodology
- [x] Verify existing DDPM/U2-Net and other closed feature issues. DDPM generates digits and U2-Net segments them after short training; the results are in the handoff.
- [x] Modularize learning objectives, noise schedules, sampling, data/collation, loss and metrics where demonstrated reuse exists. `zae_engine.diffusion` has the parts of the DDPM example, for data of any shape. Metrics needed no change.
- [x] Evaluate contrastive, distillation and self-supervised components. Added the losses `nt_xent` and `distillation`. Views and masks are functions of the collator, so there are no classes for them.
Gate: independent model/method composition demonstrated.

## Parallel documentation track (approved 2026-12-26)

Specification and verification: [documentation overhaul handoff](docs/handoff/documentation-overhaul.md).
- [x] DOC-01 Repair navigation, API generation and strict verification (curated task reference plus full source module index with legacy links).
- [x] DOC-02 Adopt PyData Sphinx Theme and MyST Markdown with isolated build tooling.
- [x] DOC-03 Pair English/Korean information architecture and same-page language switching.
- [x] DOC-04 Runnable guides and tutorials: introductory classification, independent components, signal classification, segmentation, reconstruction and conditional VAE; executable CPU checks.
- [x] DOC-05 Current validated model and research recipes, including CNN dimension conversion, U-Net foundation, AutoEncoder builder and conditional VAE research objective. Extend this baseline alongside implementation and review of Phases 2–4 (open in those phases).
- [x] DOC-06 Implement isolated dev/stable publication, source-identified immutable stable archives, publication staging checks and live revision verification.
  - Acceptance: the documentation workflow must pass both build and public DEV verification on the published source revision. Stable root publication and population of stable archives require an authorized main release and a separate live verification. Historical archives are not fabricated.
- [x] DOC-07 One documentation per package version, a menu to select it on every page, and rules for versions that the build checks. Verified on the public dev site on 2026-12-29.
- [x] DOC-08 Home page, section entry pages with cards, and Korean theme texts.

This track does not block or replace P1-02 and must not claim planned Trainer features as implemented. Main release remains approval-gated.

## Phase 5 — Developer experience
- [x] Resolve #100: every page of the public API has an example that the tests run; bilingual documentation, runnable tutorials, API navigation, CLI and release automation.
- [x] Verify installation-to-deployment example and wheel publishing.
- [x] Remove in 1.0.0: DynOPool, the former name of DynOPool1d.
- [x] Terminal output without broken lines, with one result line per epoch. Validation results are called `valid`.
- [x] Keep memory and step time constant in long epochs. Outputs are kept only where they are used.
- [x] `Trainer.smoke`: try a few steps before a long training.
- [ ] 1.1.0: `zae watch`, a screen with charts, progress and output of a training in the terminal. Merged into dev. Check by hand on Windows.
- [x] MLflowLoggerAddon, the recommended logger in the documentation and examples. WandBLoggerAddon stays available, with the same names. Resumed runs continue the same MLflow run. Tested against a local file and a local server.
- [x] `Trainer.set_log_every`: one line with the mean of the last N steps, in terminals above the bar and in files instead of a line every 30 seconds. The default output stays as it is.
- [ ] Support several devices in Trainer.smoke.
- [ ] Under consideration, for Jupyter: train without blocking, with `async` and `await`. Scripts do not need it, because `zae watch` runs them in the background. Training in another thread gave the same weights, as long as no other code drew random numbers or changed the model.
Documentation and tests accompany every phase. Defer full TensorFlow/Flax training backends, GUI and model hub.

## Branch audit (before roadmap commit)
- main: canonical baseline.
- dev: 0 ahead / 4 behind; fast-forward to main, use for future integration.
- feat/trainer: 10 ahead / 32 behind; preserve 34becb622af65dc708d4908a5469dbf746bbf998. Eight changed files include SignalHandler and test, core protocol, Trainer, MPU, state and logger. SignalHandler currently writes/saves/exits directly; collaboration is not verified complete.
- feature/commerce_lstm: 14 ahead / 1450 behind; preserve 0b858fe18cdbbe52685c0291ecc809db9a5edd27; separate legacy experiment (templates/data/notebook/dependency changes), no automatic merge.
- docs: no common ancestor; preserve (possible generated documentation branch).
- Ancestor-only branches (0 ahead): action, chore, doc, docstring, documentation, feat/cli, feat/collate, feat/deco, feat/logger, feat/loss, feat/model, feat/mpu, feat/nn, feat/ops, feat/scheduler, feat/utils, hotfix, release, test. Deletion candidates only after checking workflow references; do not delete release/deployment refs blindly.
- Branch policy: main stable; dev integration; short-lived feature branches; preserve unmerged work. No force push.
