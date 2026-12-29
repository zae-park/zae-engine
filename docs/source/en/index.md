# zae-engine

**Composable tools for AI research with PyTorch.**

Reuse training, model building, data processing, losses and metrics while keeping control of your research task.

<div class="zae-home-actions">
<a class="zae-primary" href="getting-started/quickstart.html">Run your first experiment</a>
<a href="api/modules/index.html">Browse all modules</a>
</div>

````{only} dev
Version @VERSION@ is under development and not on PyPI yet.

```bash
python -m pip install "zae-engine @ git+https://github.com/zae-park/zae-engine@dev"
```
````

````{only} stable
```bash
python -m pip install "zae-engine==@VERSION@"
```
````

This documentation describes version @VERSION@. Select the version that you have installed in the menu at the top. See [installation and versions](getting-started/install).

## Learn and explore

<div class="zae-home-grid">
<a href="getting-started/index.html"><strong>Getting started</strong>Installation and first training loop.</a>
<a href="guide/index.html"><strong>User guide</strong>Understand how components work together.</a>
<a href="tutorials/index.html"><strong>Tutorials</strong>Classification, segmentation, reconstruction and VAE examples.</a>
<a href="api/index.html"><strong>API reference</strong>Signatures, parameters, return values and methods.</a>
</div>

## Find a component

<div class="zae-component-grid">
<a href="api/trainer/index.html"><strong>Trainer</strong>Training loop, progress, add-ons</a>
<a href="api/data/index.html"><strong>Data</strong>Datasets, collators, preprocessing</a>
<a href="api/models/index.html"><strong>Models</strong>Foundations, builders, converters</a>
<a href="api/objectives/index.html"><strong>Losses &amp; metrics</strong>Objectives, evaluation</a>
<a href="api/components/index.html"><strong>Neural networks</strong>Blocks, layers, activations</a>
<a href="api/schedulers/index.html"><strong>Schedulers</strong>Learning-rate schedules</a>
<a href="api/operations/index.html"><strong>Utilities</strong>Operations, examples</a>
<a href="api/modules/index.html"><strong>All modules</strong>Full Python package hierarchy</a>
</div>

[Development, verification and releases](development/index)

```{toctree}
:hidden:
:maxdepth: 2
getting-started/index
guide/index
tutorials/index
api/index
development/index
```
