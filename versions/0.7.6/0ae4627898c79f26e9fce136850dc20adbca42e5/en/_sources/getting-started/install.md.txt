# Installation and versions

## Published package

Install a PyTorch build suitable for your machine following the [PyTorch installation guide](https://pytorch.org/get-started/locally/), then install zae-engine:

```bash
python -m pip install zae-engine
zae hello
```

The current development baseline targets Python 3.11 and PyTorch 2.5.1 CPU; Python 3.10 has build-only verification. Use a virtual environment. The newest package on PyPI is not necessarily built from this documentation's source revision.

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
