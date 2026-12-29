# zae-engine

<div class="zae-hero"><div>
<p class="zae-tagline">PyTorch research code from parts you can swap</p>
<p>Use a published architecture as it is, or replace its blocks. Write only the step of your task. The trainer does the rest, on one device or several.</p>
<p class="zae-home-actions"><a class="zae-primary" href="getting-started/quickstart.html">Run your first experiment</a> <a href="tutorials/index.html">See the tutorials</a></p>
</div><img class="only-light" src="_static/home.svg" width="640" height="455" alt="An encoder and decoder made of feature maps. One block is replaced by your own."><img class="only-dark" src="_static/home-dark.svg" width="640" height="455" alt="An encoder and decoder made of feature maps. One block is replaced by your own."></div>

:::::{container} zae-install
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
:::::

## One class for your task

:::::{container} zae-split
::::{container} zae-points
**The model is yours.** [CNNBase](api/models/CNNBase) builds a CNN from any [block](guide/models). An ordinary `nn.Module` works too.

**The step is yours.** Return a loss. [Trainer](guide/trainer) moves data, updates weights, validates and logs.

**Add what you need.** [Add-ons](guide/addons) bring mixed precision, several GPUs, checkpoints, logging and a safe stop.

The example runs as it is, on a CPU, without a download.
::::

```{literalinclude} /examples/home.py
:language: python
```
:::::

## Start from a task

::::{grid} 1 2 3 3
:gutter: 3
:class-container: zae-cards

:::{grid-item-card} First experiment
:link: getting-started/quickstart
:link-type: doc
:img-top: /images/quickstart.svg
:img-alt:

Train and validate a classifier with Trainer.
:::

:::{grid-item-card} Independent components
:link: tutorials/components
:link-type: doc
:img-top: /images/components.svg
:img-alt:

Combine a collator, a CNN and a metric without Trainer.
:::

:::{grid-item-card} Signal classification
:link: tutorials/signal-classification
:link-type: doc
:img-top: /images/signal-classification.svg
:img-alt:

Tell two frequencies apart with a 1D CNN.
:::

:::{grid-item-card} Segmentation
:link: tutorials/segmentation
:link-type: doc
:img-top: /images/segmentation.svg
:img-alt:

Find the foreground of an image, pixel by pixel.
:::

:::{grid-item-card} Reconstruction
:link: tutorials/reconstruction
:link-type: doc
:img-top: /images/reconstruction.svg
:img-alt:

Remove noise with an AutoEncoder.
:::

:::{grid-item-card} Conditional VAE
:link: tutorials/conditional-vae
:link-type: doc
:img-top: /images/conditional-vae.svg
:img-alt:

Bring your own objective to a VAE.
:::
::::

## Find a component

<div class="zae-links">
<a href="api/trainer/index.html"><strong>Trainer</strong><span>Training loop, progress, add-ons</span></a>
<a href="api/data/index.html"><strong>Data</strong><span>Datasets, collators, preprocessing</span></a>
<a href="api/models/index.html"><strong>Models</strong><span>Architectures, builders, 1D, 2D and 3D conversion</span></a>
<a href="api/objectives/index.html"><strong>Losses and metrics</strong><span>Training objectives and evaluation</span></a>
<a href="api/components/index.html"><strong>Neural networks</strong><span>Blocks, layers, activations</span></a>
<a href="api/schedulers/index.html"><strong>Schedulers</strong><span>Learning rate schedules</span></a>
<a href="api/operations/index.html"><strong>Utilities</strong><span>Operations and decorators</span></a>
<a href="api/modules/index.html"><strong>All modules</strong><span>The whole Python package</span></a>
</div>

## Go deeper

<div class="zae-links">
<a href="guide/index.html"><strong>User guide</strong><span>How the parts work together, and their limits</span></a>
<a href="guide/architectures.html"><strong>Differences from papers</strong><span>What the models are checked against, and where they differ</span></a>
<a href="guide/migration.html"><strong>Upgrading</strong><span>New in each version, and what to change</span></a>
<a href="development/index.html"><strong>Development</strong><span>Versions, roadmap and contributions</span></a>
</div>

```{toctree}
:hidden:
:maxdepth: 2
getting-started/index
guide/index
tutorials/index
api/index
development/index
```
