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

## Next action

Phase 0 accepted on 2026-12-22; see [independent review](phase-0-review.md) and [CI history](CI.md). Phase 1 design approved; start P1-01 only from updated dev according to [specification](../design/phase-1.md). Record implementation and review before advancing. GPU and excluded integrations remain unverified. Preserve this baseline reproduction recipe.
