# Installation and versions

## Published package

Install a PyTorch build suitable for your machine following the [PyTorch installation guide](https://pytorch.org/get-started/locally/), then install zae-engine:

```bash
python -m pip install zae-engine
zae hello
```

The security-update candidate requires Python 3.11.5 or newer and targets PyTorch 2.13.0 CPU. This compatibility change is subject to approval and does not describe older published wheels. Use a virtual environment. The newest package on PyPI is not necessarily built from this documentation's source revision.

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

- Load only trusted checkpoints. New StateManager checkpoint files retain the existing extension but use a restricted tensor/state format. Legacy raw-pickle optimizer/scheduler files require an explicit `load_state(allow_legacy_pickle=True)` migration on a trusted local file. Never use the option for downloaded or untrusted files.
- Image URL loading validates HTTP(S) responses, size, pixel count and supported single-frame format. It is not an SSRF filter or a sandbox for untrusted images.
- Pretrained BERT uses safetensors with remote code disabled; UNet weights use restricted loading.
- Unpatched advisories and the status of security review are tracked in the [security design](https://github.com/zae-park/zae-engine/blob/fix/security-baseline/docs/design/security.md). Previously published distributions are not retroactively patched.
