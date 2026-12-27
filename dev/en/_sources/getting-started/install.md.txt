# Installation and versions

## Published package

Install a PyTorch build suitable for your machine following the [PyTorch installation guide](https://pytorch.org/get-started/locally/), then install zae-engine:

```bash
python -m pip install zae-engine
zae hello
```

The security-updated development source requires Python >=3.11.5 and <3.13 (Python 3.11 or 3.12) and targets PyTorch 2.13.0 CPU. This approved development compatibility change does not describe older published wheels. Use a virtual environment. The newest package on PyPI is not necessarily built from this documentation's source revision.

### Tested versions

| Python | PyTorch | System | Evidence |
| --- | --- | --- | --- |
| 3.11, 3.12 | 2.13.0 CPU | Linux, Windows | Full test suite on every change |
| 3.12 | 2.16.0 | Linux, run on CPU | Full test suite once, on 2026-12-26 |
| 3.12 | 2.13.0 with CUDA 13.0 | Windows, one RTX 3070 | Precision, checkpoint and add-on combination tests, and two processes sharing the GPU, last on 2026-12-27 |

Other versions in the allowed range (Python >=3.11.5,<3.13 and PyTorch >=2.13,<3) can be installed but are not tested. Training on several GPUs and on macOS is not tested. See [Migrating from 0.7.6](../guide/migration.md) before you upgrade existing code.

## Source checkout

For examples matching the documentation, check out the corresponding source commit or release tag, then:

```bash
python -m pip install .
python -m pip check
zae hello
```

Use the [repository CPU recipe](https://github.com/zae-park/zae-engine/blob/dev/docs/handoff/CURRENT.md) and `requirements-cpu-py311.txt` for a reproducible development environment.

## Optional integrations

- `pip install "zae-engine[bert]"` enables the optional Transformers dependency.
- `pip install "zae-engine[web_log]"` enables optional web logger clients in the current source package.
- Pretrained torchvision weights require a compatible torchvision installation and downloads.
- CUDA and distributed execution are separate validation targets; a CPU pass is not evidence of GPU support for every combination.

The quickstart needs only a CPU and locally generated data.

## Security boundaries

- Load only trusted checkpoints. New StateManager checkpoint files retain the existing extension but use a restricted tensor/state format. Legacy raw-pickle optimizer/scheduler files require an explicit `load_state(allow_legacy_pickle=True)` migration on a trusted local file. The option accepts only a Boolean, not strings or integers. Never use it for downloaded or untrusted files. SchedulerChain stores child state dictionaries, not objects: rebuild the same chain and optimizer before loading. Object-containing torch archives are not accepted by the restricted loader; the explicit opt-in is only for trusted older raw pickle files.
- Image URL loading validates HTTP(S) responses, size, pixel count and supported single-frame format. It also rejects 32-bit integer images containing INT32_MIN, which can crash Pillow's ImageMath (CVE-2026-137940, not yet fixed upstream). Do not run ImageMath division or modulo on untrusted images. It is not an SSRF filter or a sandbox for untrusted images.
- Pretrained BERT uses safetensors with remote code disabled; UNet weights use restricted loading.
- Unpatched advisories and the status of security review are tracked in the [security design](https://github.com/zae-park/zae-engine/blob/dev/docs/design/security.md). Previously published distributions are not retroactively patched.
