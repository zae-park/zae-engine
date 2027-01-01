# Installation and versions

## Select your version

This page describes version @VERSION@. Each version has its own documentation. Print the installed version, then select it in the menu at the top:

```bash
python -c "from importlib.metadata import version; print(version('zae-engine'))"
```

The menu keeps the page if it exists in the other version. **stable** is the latest release, and **dev** is the next version, which can still change.

## Install

Install a PyTorch build suitable for your machine following the [PyTorch installation guide](https://pytorch.org/get-started/locally/), then install zae-engine:

````{only} dev
Version @VERSION@ is not released yet. The command installs the current state of the dev branch, which can be newer than this page.

```bash
python -m pip install "zae-engine @ git+https://github.com/zae-park/zae-engine@dev"
```
````

````{only} stable
```bash
python -m pip install "zae-engine==@VERSION@"
```
````

Check the installation:

```bash
zae hello
```

Version @VERSION@ requires Python >=3.11.5 and <3.13 (Python 3.11 or 3.12) and is tested with PyTorch 2.13.0 on CPU. Use a virtual environment.

### Tested versions

| Python | PyTorch | System | Evidence |
| --- | --- | --- | --- |
| 3.11, 3.12 | 2.13.0 CPU | Linux, Windows | Full test suite on every change |
| 3.12 | 2.16.0 | Linux, run on CPU | Full test suite once, on 2026-12-26 |
| 3.12 | 2.13.0 with CUDA 13.0 | Windows, one RTX 3070 | Precision, checkpoint and add-on combination tests, and two processes sharing the GPU, last on 2026-12-27 |

Other versions in the allowed range (Python >=3.11.5,<3.13 and PyTorch >=2.13,<3) can be installed but are not tested. Training on several GPUs is tested with two GPUs on Linux. macOS is not tested. See [Upgrading](../guide/migration.md) before you upgrade existing code.

## Source checkout

This page was built from commit `@REVISION@`. To run exactly the documented code, check it out and install it:

```bash
git clone https://github.com/zae-park/zae-engine
cd zae-engine
git checkout @REVISION@
python -m pip install .
python -m pip check
zae hello
```

Use the [repository CPU recipe](https://github.com/zae-park/zae-engine/blob/@REVISION@/docs/handoff/CURRENT.md) and `requirements-cpu-py311.txt` for a reproducible development environment.

## Optional integrations

Add the name of an extra in brackets to the package in the command above, for example `zae-engine[bert]`, or `".[bert]"` in a source checkout.

- `bert`: Transformers.
- `mlflow`: logging to MLflow.
- `web_log`: logging to W&B.
- `onnx`: export of models to ONNX files.
- Pretrained torchvision weights require a compatible torchvision installation and downloads.
- CUDA and distributed execution are separate validation targets; a CPU pass is not evidence of GPU support for every combination.

The quickstart needs only a CPU and locally generated data.

## Security boundaries

- Load only trusted checkpoints. New StateManager checkpoint files retain the existing extension but use a restricted tensor/state format. Legacy raw-pickle optimizer/scheduler files require an explicit `load_state(allow_legacy_pickle=True)` migration on a trusted local file. The option accepts only a Boolean, not strings or integers. Never use it for downloaded or untrusted files. SchedulerChain stores child state dictionaries, not objects: rebuild the same chain and optimizer before loading. Object-containing torch archives are not accepted by the restricted loader; the explicit opt-in is only for trusted older raw pickle files.
- Image URL loading validates HTTP(S) responses, size, pixel count and supported single-frame format. It also rejects 32-bit integer images containing INT32_MIN, which can crash Pillow's ImageMath (CVE-2026-137940, not yet fixed upstream). Do not run ImageMath division or modulo on untrusted images. It is not an SSRF filter or a sandbox for untrusted images.
- Pretrained BERT uses safetensors with remote code disabled; UNet weights use restricted loading.
- Unpatched advisories and the status of security review are tracked in the [security design](https://github.com/zae-park/zae-engine/blob/dev/docs/design/security.md). Previously published distributions are not retroactively patched.
