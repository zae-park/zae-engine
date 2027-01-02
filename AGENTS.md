# Working on zae-engine

Read [TODO.md](TODO.md) and [the current handoff](docs/handoff/CURRENT.md) first. The roadmap defines scope. Record the starting commit, environment, changes, commands, failures, exclusions and next action in the handoff before leaving work.

## Branches and contributions

- Start focused branches from updated dev. Target dev for integration and keep main stable. Preserve unmerged branches. Do not force-push or merge unrelated history.
- Check git status first. Keep local experiments, datasets, credentials, downloaded weights, virtual environments and generated reports out of commits.
- Preserve public imports and Trainer.add_on compatibility. Document API changes and add focused regression tests with each fix. Keep optional services and downloads out of default imports and CPU tests.
- Use the existing Python style, four-space indentation and Black line length 120. Keep installation instructions and bilingual user documentation consistent when changing usage. Follow the [version rules of the documentation](docs/README.md#versions).

## Verification and review

- Follow the [wheel recipe](docs/handoff/CURRENT.md). Run targeted source tests during development with python -m pytest tests/path. Rebuild and reinstall before running python -I scripts/run_cpu.py against the wheel.
- Explain dependency changes and update CPU pins when needed. Verify a clean runtime import before installing pytest. Report GPU, online and credential-dependent runs separately. Never infer CUDA results from CPU skips.
- CI tests a pushed branch on one Linux and one Windows environment. Merges into dev only publish the dev documentation. A pull request tests all environments and audits the dependencies, so open one from dev to main before each release. The release from main runs the full tests and the audit once more.
- PRs should identify the roadmap item, behavior change, compatibility risks, tests, coverage and remaining gaps. Reviewers check public imports, reproducibility, failure paths and whether any tests were silently excluded. Inspect the diff and run git diff --check before submission.
