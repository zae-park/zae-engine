# P1-01 · Core execution contract

2026-12-23 · [Design](../design/phase-1.md) · [Roadmap](../../TODO.md) · [Phase 0 approval](phase-0-review.md)

Started from refreshed dev 3af58e5679682c1690b0965f14c8811248825da6. Implementation f49ee1a7df5ac63d5cd68ed7c773653529e5e2c1 on feat/p1-01-core. Integration target dev. **Independent review pending. Do not start P1-02 until approval.**

## Changes and compatibility

- Kept Trainer.add_on returning a subclass, AddOnBase.apply, public imports and step dictionaries. Added overridable batch transfer, forward/loss, backward, clipping, update and scheduler methods. Logging and check_better remain overridable. See the [English](../../zae_engine/trainer/README_trainer.md) and [Korean](../../zae_engine/trainer/README_trainer-ko.md) migration notes.
- ProgressChecker exposes completed_epochs, consumed_batches and optimizer_updates. Existing get_epoch/get_step remain one-based. Count successfully logged batches including validation and inference. An update remains counted if later scheduling or logging fails. None and empty batches do not commit. A nonempty training pass still completes when a policy skips an optimizer update.
- Optional scheduler, explicit skip, per-update scheduling and validation-first epoch scheduling are covered. ReduceLROnPlateau receives explicit metrics or current loss. Custom step kwargs are preserved, including exceptions. Mode restoration covers validation and inference failures. Commit progress before calling check_better with the legacy zero-based index.
- Scheduler tests now call the optimizer before scheduling. Escalating UserWarning exposed an extra first-child step during SchedulerChain construction. Restoring the first cached rates removes that step. The first learning rate may differ from old experiments. Nonempty inference fixtures no longer randomly select zero samples. Dedicated tests cover empty input.
- Overrides bypassing super must implement their own skipped hooks and counters. PrecisionMixerAddon still replaces run_batch. No precision, distributed, checkpoint format, add-on protocol or lifecycle redesign is included.

## Verification

Windows x64, CPython 3.11.8, uv 0.14.0, torch 2.5.1+cpu, torchvision 0.20.1+cpu. No dependency or CI selection changes.

1. Ran `python -m pytest tests/trainer tests/schedulers --ignore=tests/trainer/addons/test_web_logger.py -W error::UserWarning -q --tb=short` with OMP_NUM_THREADS=2. Final result 44 passed, 6 GPU skips, one existing StateManager torch.load FutureWarning.
2. Rebuilt with `uv build --wheel` and used the Phase 0 recipe below with a new .baseline/p101 environment and explicit uv --python target. Both uv pip checks passed (59 then 65 packages). Before pytest installation the isolated imports, CLI module and ECG/MRI smoke checks passed. Local wheel SHA-256 E451DFAE7F2B84076B9F09BEC31502A0B1D60F5FA2C8024EFDA8E5CA875B4A12.
3. Ran `python -I scripts/run_cpu.py` against site-packages. 412 passed, 0 failed, 7 skipped, 1 deselected, 4 warnings in 70.60 s. Statement coverage 2,408/3,101 (77.65%) for zae_engine, above 75% and below the 80% target. No scheduler ordering warning. Existing tensor copy, mask type and checkpoint warnings remain.
4. GPU skips include nested autoencoder, precision and multi-GPU tests. URL image deselected. BERT downloads and web loggers excluded before collection. GPU gate remains pending. The full pretrained BERT tests remain excluded even though offline backend construction passed.

### Hosted verification on dev 53787c1fcce89914df3e90aa5c26bfedb85343cc

[Unittest](https://github.com/zae-park/zae-engine/actions/runs/51104033741) passed both Python 3.11 installed-wheel jobs with 412 passes, 0 failures, 7 GPU skips, 1 deselection and 4 warnings per runner. Both instantiated BertModel offline.

| Runner | Covered statements | Coverage | Test time |
| --- | --- | --- | --- |
| [Windows](https://github.com/zae-park/zae-engine/actions/runs/51104033741/job/157806529152) | 2,410 / 3,101 | 77.72% | 54.16 s |
| [Ubuntu](https://github.com/zae-park/zae-engine/actions/runs/51104033741/job/157806530238) | 2,407 / 3,101 | 77.62% | 96.29 s |

[Build](https://github.com/zae-park/zae-engine/actions/runs/51104034876) passed on Python 3.10 and 3.11. Python 3.10 is build-only. [Documentation](https://github.com/zae-park/zae-engine/actions/runs/51104033630) and [W&B login](https://github.com/zae-park/zae-engine/actions/runs/51104033623) passed. Production Pages and logger integrations were not exercised. These checks do not constitute independent approval.

## Next action

Independently review P1-01, especially skipped updates, custom schedulers, changed initial chain rate, legacy overrides and checkpoint order. P1-02 remains blocked. The following reproduction recipe and results are historical Phase 0 records.

---

# Phase 0 · Baseline recovery

2026-12-21 · dev (prepared on chore/baseline-recovery) · base dev/main 69422c506bd58e7a9908affa9023bfa4f4858eb4

[Roadmap](../../TODO.md) · [Working agreement](../../AGENTS.md) · [Audit and unfinished code](phase-0-audit.md) · [PR inventory](pull-requests.md)

## Implementation

- Built zae-engine 0.7.6 with poetry-core 2.1.3. Declared runtime torch >=2.5.1,<3, numerical, parquet and state dependencies. Removed the forced CUDA 11.7 sources. The CPU snapshot uses NumPy 1.26.4. Refresh pins together and validate the resulting wheel in a fresh environment.
- Deferred transformers to bert_base and web clients to logger access. Install zae-engine[bert] or zae-engine[web-log] for those integrations. The old web_log dependency group is now an extra. Pretrained torchvision models and the DDPM example require a compatible torchvision installation.
- Removed the accidental pytest dependency from nibabel.testing by reading nibabel's packaged MRI sample directly. The smoke check runs before pytest is installed.
- Recovered ProgressChecker.set_epoch from feat/trainer. Seven tests cover restore, invalid values, increments and reset. No full resume or signal handling claim.
- Replaced five empty loss and metric tests. Corrected GIoU keyword forwarding to giou after reproducing a missing img1 TypeError. Interval identity, binary-label cases and MSE are covered. Generalized IoU on disjoint intervals and mIoU class range/zero handling still need review.
- Added isolated wheel tests, XML coverage and CI artifacts. An early run measured the checkout instead of the wheel and reported 0%. The runner now targets the imported package directory and rejects a source checkout.

## Reproduction

Use a fresh checkout with CPython 3.11 and uv 0.14.0 on PATH. Run from the repository root. Use the explicit environment interpreter for the smoke check and suite. In Bash replace the PowerShell interpreter assignment with py=.venv/bin/python and omit the leading ampersands.

```powershell
uv build --wheel
uv venv .venv --python 3.11
$py = ".venv/Scripts/python.exe"
uv pip install --no-deps --index-url https://download.pytorch.org/whl/cpu torch==2.5.1+cpu
uv pip install -c requirements-cpu-py311.txt dist/zae_engine-0.7.6-py3-none-any.whl
uv pip check
& $py -I -c "import zae_engine, zae_cli.main; from zae_engine.utils.io import example_ecg, example_mri; example_ecg(); example_mri(); print(zae_engine.__file__)"
uv pip install --no-deps --index-url https://download.pytorch.org/whl/cpu torchvision==0.20.1+cpu
uv pip install -r requirements-cpu-py311.txt
uv pip check
& $py -I scripts/run_cpu.py
```

## Validation matrix

| Environment | Scope | Evidence |
| --- | --- | --- |
| Windows x64, CPython 3.11.8, torch 2.5.1+cpu, torchvision 0.20.1+cpu | Local CPU baseline | Clean install, runtime checks and tests below |
| Ubuntu and Windows, Python 3.11, same CPU pair | CI test jobs | Passed on e09b243, Ubuntu 76.93% and Windows 77.22% |
| Ubuntu, Python 3.10 and 3.11 | CI build jobs | Both wheel builds passed on e09b243 |
| CUDA, multi-GPU, other Python/PyTorch pairs | Outside verified matrix | Unverified |

The Python metadata range ^3.10 is broader than the tested combination. The CPU snapshot is a set of exact versions, not a universal lock. Documentation builds passed. Production publishing and Poetry development groups remain unverified.

## Local results

Both uv pip checks passed (59 runtime packages, 65 with test tools and torchvision). Isolated import resolved to site-packages. CLI module, ECG and MRI sample loading passed. MRI shape was (128, 96, 24, 2).

Final installed-wheel run on 2026-12-21 completed in 62.06 s. **392 passed, 0 failed, 7 skipped, 1 deselected, 7 warnings**. Statement coverage for zae_engine was **76.93%** (2,337 of 3,038). The provisional CI floor is 75%. Historical target #109 remains 80%. The runner was renamed from test_cpu.py to run_cpu.py after the run to prevent accidental pytest collection. Only its usage text changed.

- GPU skips cover one nested autoencoder, five precision cases and one multi-GPU case.
- The URL image test was deselected. BERT download and web logger modules were excluded before collection and are outside these counts.
- Warnings concern tensor copy construction, attention mask type mismatch, scheduler ordering and torch.load defaults. Review checkpoint loading and scheduler state during Phase 1.
- Reproduced failures fixed here include the pytest runtime import and GIoU binding. No remaining failures in the selected suite. Workflow YAML parsed locally. See [hosted results](CI.md) for the independent runner checks.

Local wheel SHA-256 was 0076B01FC94C52C8BC8C7E30E90DD90BA834F10DCDF54598D226D353CF868FD6.
