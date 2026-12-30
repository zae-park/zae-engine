# User guide

Read only the parts you need. The training loop, data tools and models work separately, and all use ordinary PyTorch tensors and modules.

## Train

::::{grid} 1 1 2 2
:gutter: 3
:class-container: zae-cards

:::{grid-item-card} Trainer
:link: trainer
:link-type: doc

How to write the training step, and how progress and scheduling work.
:::

:::{grid-item-card} Add-ons
:link: addons
:link-type: doc

Checkpoints, mixed precision, several GPUs, logging, and your own.
:::
::::

## Build models

::::{grid} 1 1 2 2
:gutter: 3
:class-container: zae-cards

:::{grid-item-card} Architectures and builders
:link: models
:link-type: doc

Foundations, builders, your own blocks, and conversion between dimensions.
:::

:::{grid-item-card} Inputs, outputs and published architectures
:link: architectures
:link-type: doc

Shapes, checks against other implementations, and differences from papers.
:::

:::{grid-item-card} Layers, schedulers and operations
:link: components
:link-type: doc

Small tools for your own code.
:::
::::

## Prepare and evaluate

::::{grid} 1 1 2 2
:gutter: 3
:class-container: zae-cards

:::{grid-item-card} Data and preprocessing
:link: data
:link-type: doc

Collators and the shapes of labels.
:::

:::{grid-item-card} Losses and metrics
:link: objectives
:link-type: doc

Which function fits which task.
:::
::::

## Deploy

::::{grid} 1 1 2 2
:gutter: 3
:class-container: zae-cards

:::{grid-item-card} Export to ONNX
:link: deployment
:link-type: doc

Run a trained model without PyTorch, with checked results.
:::
::::

## Change versions

::::{grid} 1 1 2 2
:gutter: 3
:class-container: zae-cards

:::{grid-item-card} Upgrading
:link: migration
:link-type: doc

New in each version, and what to change.
:::
::::

```{toctree}
:hidden:
:maxdepth: 1
trainer
addons
migration
models
architectures
data
objectives
components
deployment
```
