# User guide

Choose the components needed for a research task. The training loop, data pipeline and model construction are independent concerns, all using ordinary PyTorch tensors and modules.

## Train

::::{grid} 1 1 2 2
:gutter: 3
:class-container: zae-cards

:::{grid-item-card} Trainer
:link: trainer
:link-type: doc

Write the step of your task. How progress and scheduling work.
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

:::{grid-item-card} Contracts and papers
:link: architectures
:link-type: doc

Shapes, checks against other implementations, and differences from papers.
:::

:::{grid-item-card} Layers, schedulers and operations
:link: components
:link-type: doc

Smaller parts for your own code.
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
```
