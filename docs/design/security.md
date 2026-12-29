# Security Track — dependency recovery and safe I/O

Date: 2026-12-26. Baseline: `0ae4627898c79f26e9fce136850dc20adbca42e5` (main/dev), package 0.7.6. Integration target: dev; main/PyPI require separate approval. Phase 0 and P1-01 approvals remain historical; P1-02 is held until security exit review. Preserve the P1-06 versioned checkpoint design boundary.

## SEC-01 Inventory and risk

Authenticated Dependabot snapshot: 183 open, 2 closed; 10 critical, 81 high, 62 moderate, 30 low. 121 distinct package/title combinations (not independently deduplicated by GHSA for every alert). 62 duplicate manifest findings; 180 alert records have patches, 3 do not. Findings in `pyproject.toml` (121) and `requirements-cpu-py311.txt` (62); the latter includes tests as well as runtime. 129 records opened Dec 26; a representative alert attributes opening to comparison 69422c5..0ae4627. This is not evidence of compromise. Do not dismiss alerts to improve counts.

| Package | Alerts | Dependabot group target | Scope/action |
| --- | ---: | --- | --- |
| Pillow | 122 | >=13.0.0 | Direct runtime, both manifests; all critical records. External image I/O. |
| filelock | 44 | >=4.3.0 | Transitive runtime; resolve via parent and constraints; avoid forcing incompatibility. |
| transformers | 6 | >=5.25.0 | Optional BERT; verify API offline. |
| tornado | 4 | >=6.6.1 | Dev/notebook transitive. |
| soupsieve | 3 | >=4.0.0 | Dev transitive; also check docs environment. |
| pytest | 2 | >=9.0.3 | Test, both manifests; verify plugins and collection. |
| protobuf | 1 | >=5.29.6 | Optional logging transitive; verify compatible parent. |
| torch | 1 | >=2.13.0 | Direct runtime; matching CPU torchvision, actual Python/OS wheels. Independently, CVE-2025-32434 requires >=2.6.0 for weights-only loading. |

Representative GitHub alerts: #174/#48, #74, #125, #93, #94, #127, #59, #65. Unpatched: #67 (GHSA-x9r9-c232-4q39, transformers, high, affected >=4.49.0 <=5.8.1; candidate above range is not equivalent to an advisory-confirmed patch); #58/#187 (GHSA-rr9w-vmjp-9cg9, Pillow, moderate, affected <=13.0.0, no patched release recorded). Cite upstream advisories and check live version ranges again at exit. Do not claim 180 fixes until rescanned after main approval.

## SEC-02 Dependency resolution

- Confirm available wheels and Requires-Python for supported platforms. Python 3.10 is build-only in previous CI; preserve declared compatibility or request an explicit supported-version decision, never silently drop it. Python 3.11 CPU Windows + Ubuntu are the prior test baseline.
- Check candidate upgrades as a set, including torch/torchvision pairing, NumPy ABI, BERT and optional logger requirements, pytest plugins, docs toolchain. Regenerate reproducible CPU constraints from a recorded resolver command, not blanket overrides. Use official PyPI and official PyTorch CPU index; keep optional integrations separate. Validate both `pyproject.toml` and CI pins; no insecure downgrade to make CI pass.
- Record blockers by package, manifest, affected range, availability, resolution and alternative. Main and PyPI are not changed in this track until explicitly approved.

## SEC-03 Minimal safe I/O boundary

- Weight loading uses explicit `weights_only=True` on patched PyTorch only and CPU mapping for model weights. New optimizer/scheduler state writes use `torch.save` on the existing `.zae` filenames; safe load by default. Legacy raw pickle is not automatically loaded; only an explicit trusted-local opt-in permits it. No fallback from a failed safe ZIP load to unrestricted pickle. Deserialize all state files before applying any state; full atomic resume and schema versioning remain P1-06. No trust claim for hostile files; safe weights-only does not guarantee resource safety.
- External image I/O accepts HTTP(S) URLs selected by the caller, bounded download, timeout, allowlisted single-frame image formats and pixel limit; validate actual bytes before saving. Reject unsupported multi-frame formats/features rather than decode arbitrary frames. No SSRF sandbox: callers must not expose arbitrary URL fetching to untrusted web clients. No automatic network access during tests.
- BERT fixed model IDs, explicit `trust_remote_code=False`, safetensors-only pretrained weights. No arbitrary remote model identifiers, no remote-code opt-in. Preserve public imports. Mock download boundaries offline.

## SEC-04 Continuous verification

- Run advisory audit on reproducibly resolved installed wheel CPU and optional/docs environments, with real reports attached; report audit DB access failure rather than interpreting as clean. Group Dependabot updates by compatible dependency family; no auto-merge. Security update configuration must not automatically widen permissions or trigger releases. A new critical/high applicable finding blocks approval; no silent blanket ignore. Temporary exception requires GHSA, affected scope, owner, mitigation, review date, explicit approval.
- Build wheel; clean install and `uv pip check`; targeted source regressions; installed-wheel CPU suite on Windows/Ubuntu including P1-01, coverage >=75% (80% target); docs strict bilingual build + runnable examples; offline BERT construction; optional integrations and GPU separately reported.

## SEC-05 Independent review and exit

Dev review evidence: current source SHA, dependency graph/pins, exact environment, clean wheel install, test counts, scope/exclusions and unresolved advisory inventory. Independent approval required before main/PyPI. After approved main update, inspect Dependabot re-scan, verify stable Pages, document residuals and separately approve patched PyPI version. Historical 0.7.6 artifacts are not retroactively repaired. P1-02 resumes only after security exit decision. No claim of complete GPU, remote-service or arbitrary-input safety.

## Implemented baseline / approval boundary

- Approved runtime support: Python >=3.11.5,<4 (maintainer approved dev integration on 2026-12-26; main/PyPI and security exit remain gated). Pillow 13 requires >=3.11; soupsieve 4 requires >=3.11.5. Python 3.10 was build-only. CPU pins resolve identically for Linux/Windows 3.11.18 and Linux 3.11.5. Actual local Linux install used 3.11.18. Hosted Linux/Windows Python 3.11 CPU suite passed; Python 3.11 and 3.12 wheel builds passed. Other runtime minors and GPU not validated.
- W&B 0.16.x conflicts with protobuf >=5.29.6; 0.17.9 with Neptune 1.14.0.post2 and protobuf 5.29.6 installs and imports. Neptune was removed on 2026-12-26 after its service shut down. Candidate wheel uses a bounded 0.17 range. Actual service authentication/training is not validated.
- Additional documentation findings: docutils 0.21.2 CVE-2026-144963 and CVE-2026-144966 (patched >=0.23.1). Python 3.11 Sphinx constraints prevent that upgrade. Separate docs-only Python 3.13.5, Sphinx 9.2.0, MyST 5.2.1, PyData theme 0.25.0, docutils 0.23.2, soupsieve 4.1.6 resolve and pass strict EN/KO HTML build. The new docs theme passed hosted browser and guide validation; runtime CPU validation remains Python 3.11.
- Actual dependency audits (pip-audit 2.10.1, PyPI service, strict, installed inventory): CPU 65 packages; BERT 79; combined BERT/web_log 120; standalone dev 110; each finds only Pillow GHSA-rr9w-vmjp-9cg9 / CVE-2026-137940, with no fix. Docs Python 3.13: 34 packages, no known findings. No waived or ignored advisory. Transformer no-fix GHSA-x9r9-c232-4q39 remains in the original GitHub alert inventory; candidate 5.27.1 is outside recorded affected interval and local audit did not report it. The authoritative default-branch scan has not been rerun.
- Strict audit workflow intentionally fails on findings (including residual Pillow); no exception authorized. Dependabot version-update PRs target dev; default-branch security updates/settings remain unchanged. Candidate is not yet a security exit or release.

## Follow-up acceptance (SEC-R01 through SEC-R05)

- SEC-R01: SchedulerChain uses a versioned data-only state envelope, restores into the existing children, validates topology and progress before changing the chain, and preserves the shared optimizer. Restore optimizer state before scheduler state. Only named chain fields are restored, so torch-internal fields that differ between versions are ignored, and 0.7.6 chains without cached rates take them from the active child. Torch schedulers with total_iters, such as LinearLR, are accepted as children. Raw legacy pickle migration requires explicit trust; object-bearing torch archives remain rejected. This is not atomic full training resume (P1-06).
- SEC-R02: accept only a Boolean for the legacy pickle permission; reject other types before state loading, never silently opt in or fall back.
- SEC-R03: correct development Requires-Python to >=3.11.5,<3.13 (NumPy 1.x wheel availability). CPU wheel tests on both 3.11 and 3.12, Linux and Windows. Documentation remains on isolated 3.13. Historical published wheels unchanged.
- SEC-R04: the combined audit resolves every Poetry group and extra directly from metadata on both supported Python minors; CPU and individual extras remain separately audited, with docs isolated. Scheduled checks target both main and dev after the default branch carries the workflow. Audit actual installed versions, fail on findings and missing data, retain reports and commit identity.
- SEC-R05: a main push whose package version has no release tag triggers reusable strict audit and full CPU test gates before uv build/publish; already tagged versions are not released again. The version stays pending after a failed gate, so a later fix without another version change is still released. The tag points at the published commit. No permission to publish or update main in this follow-up.
- Pillow CVE-2026-137940 / GHSA-rr9w-vmjp-9cg9: as of 2026-12-26 the advisory still lists no patched published package; resolving Pillow >=13.1,<14 failed. No vulnerability-independent downgrade, arbitrary fork, or audit waiver. The package does not invoke the affected ImageMath operations, and image_from_url rejects the INT32_MIN pixels that trigger the crash. Every release checked from 11.3.0 to 13.0.0 is affected and wfdb pulls Pillow in through matplotlib, so neither a downgrade nor dropping the direct dependency helps. Upstream patch availability must be rechecked before release; any temporary exception must be explicitly approved separately. Security exit remains HOLD if the finding remains.

## Approved audit exceptions

| Advisory | Approved | Valid through (UTC) | Reason |
| --- | --- | --- | --- |
| Pillow CVE-2026-137940 / GHSA-rr9w-vmjp-9cg9 | 2026-12-26, by the maintainer | 2027-01-25 | No fixed release. The package does not use ImageMath and image_from_url rejects the triggering pixels. |

This supersedes the earlier statements that no exception was authorized, for this advisory only. The audit workflow enforces the end date and still fails on any other finding. Remove the exception as soon as a fixed Pillow release is adopted. Extending it needs a new approval. It does not authorize a main or PyPI release.

Checked again on 2026-12-29: Pillow 13.0.0 is still the newest release and is affected, so the exception stays as approved. After main was updated for 0.9.0, GitHub closed all alerts but two, both for this advisory. The entry is not extended.

## Independent review before 0.8.0 (2026-12-27)

A reviewer who had not written the code examined `f9fc1d16`: 54 attempts to load malicious or damaged files, the temporary files of distributed training, image downloads, the workflows, fresh dependency resolutions on Python 3.11 and 3.12, the commits and the built packages. No code ran through a default load path, and the only advisory was the approved one for Pillow.

One finding blocked the release and is fixed on fix/release-0.8.0-review: pretrained ResNets called torchvision with wrong arguments. The call failed, and the obvious correction would have loaded pickle files without `weights_only=True`. Also fixed: malformed fields in checkpoints, non-atomic image files, the Kaggle token visible to a whole job, unpinned third-party actions in jobs with secrets, and too low version floors of scikit-learn and tqdm. The unused workflow code_review_gpt.yml was removed with the approval of the maintainer. It could have passed secrets to a third-party action on a comment by anyone.

Known and accepted for 0.8.0:

- Processes started by `run` exchange gradients and Python objects over unauthenticated sockets of PyTorch. Use distributed training only in a trusted network. With `init_method="tcp://..."`, PyTorch also listens on all interfaces.
- `load_state` can apply the model before an optimizer file with a wrong structure fails. `load_checkpoint` rolls back.
- `timeout` of image_from_url applies to each socket operation, not to the whole download.
- Old fsspec versions with an advisory satisfy the declared range. New installations get a fixed one.
- main has no required status checks. PyPI uses a long-lived token instead of Trusted Publishing.
