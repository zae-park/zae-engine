# Phase 0 CI history

## Original failure at 69422c5

- Unittest on [dev](https://github.com/zae-park/zae-engine/actions/runs/50658760833) and [main](https://github.com/zae-park/zae-engine/actions/runs/50658756377) failed in Generate coverage report. Both had 386 passes, 15 skips and four BERT failures. The dev job installed torch 2.0.1+cu117 and transformers 4.57.6, but AutoModel reported PyTorch unavailable during pretrained setup. The job failed before the separate Codecov upload. The CPU jobs pin torch 2.5.1+cpu and run an offline AutoModel construction check with the same Transformers version. This tests backend detection separately from the four download-dependent cases. Those cases remain unverified.
- Deploy Documentation on [dev](https://github.com/zae-park/zae-engine/actions/runs/50658760816) and [main](https://github.com/zae-park/zae-engine/actions/runs/50658756457) built both languages and the redirect. Git rejected the PAT_GITHUB credential at push time with invalid username or token and exit 128. The logs do not establish whether the secret expired. Sphinx duplicate reference diagnostics were separate from that failure.
- Documentation now uses a CPU environment and checks both HTML entry points. Dev and PR jobs upload an artifact. Only main pushes may publish, using a dedicated job with contents write and GITHUB_TOKEN. Force-orphan was removed. No credential changes or production publication were attempted. Verify the docs branch update and the live Pages site independently on an approved main release. A token-created commit may not trigger a separate Pages build.

## Verified implementation on dev

[Phase 0 implementation e09b243086cc0fd538ff31cbe3715f1c1341c408](https://github.com/zae-park/zae-engine/commit/e09b243086cc0fd538ff31cbe3715f1c1341c408) was pushed from local dev on 2026-12-21. Original main and dev were both 69422c5. The work had previously been uncommitted on chore/baseline-recovery. The subsequent handoff commit changes documentation only.

| Check | Result |
| --- | --- |
| [Build](https://github.com/zae-park/zae-engine/actions/runs/50826496261) | Ubuntu wheels built and uploaded for Python 3.10 and 3.11 |
| [Ubuntu CPU](https://github.com/zae-park/zae-engine/actions/runs/50826496046/job/156862361532) | 392 passed, 7 skipped, 1 deselected, 7 warnings, 76.93%, 97.30 s |
| [Windows CPU](https://github.com/zae-park/zae-engine/actions/runs/50826496046/job/156862362295) | 392 passed, 7 skipped, 1 deselected, 7 warnings, 77.22%, 56.93 s |
| [Deploy Documentation](https://github.com/zae-park/zae-engine/actions/runs/50826496333) | English and Korean entry points verified, documentation artifact 17447733021 uploaded, publish skipped on dev |
| [W&B log test](https://github.com/zae-park/zae-engine/actions/runs/50826496176) | Login workflow passed. Does not exercise the logger test module |

Both CPU jobs validated clean installation, metadata, ECG/MRI imports and offline BertModel construction with Transformers 4.57.6. Coverage XML artifacts were uploaded and Codecov queued the Ubuntu report. Local rerun on the installed wheel reproduced 392 passes, 7 skips, 1 deselection, 7 warnings and 76.93% in 64.91 s. See [CURRENT.md](CURRENT.md) for the commands and excluded tests.

## Independent review items

- Current coverage exceeds the provisional 75% floor and remains below the 80% goal. Compare the new selected CPU suite separately from the old suite.
- CUDA, multi-GPU, full pretrained BERT downloads, web logger integrations, external image requests and live Pages publication remain unverified.
- Both HTML builds reported 64 warnings each, including missing optional imports for torchvision, gensim and wandb. Repeated numeric references in layer docstrings still produce nonfatal duplicate-target diagnostics. Check generated API completeness before publication.
- Runner logs warn about older Node action runtimes. Review action upgrades separately. GitHub also reported 53 Dependabot alerts on the default branch at push time. This is a repository notification, not an assessment of the new wheel.
- Independent approval remains pending. No Phase 1 changes are authorized by this report.
