# Tutorials

Every example generates its own data and runs on a CPU. You need no account, pretrained weights or external dataset. The examples show how to use the package. They do not measure model quality. Start with [classification training](../getting-started/quickstart).

::::{grid} 1 2 2 2
:gutter: 3
:class-container: zae-cards

:::{grid-item-card} Components on their own
:link: components
:link-type: doc
:img-top: /images/components.svg
:img-alt:

Use a collator, a CNN and a metric without Trainer.
:::

:::{grid-item-card} Signal classification
:link: signal-classification
:link-type: doc
:img-top: /images/signal-classification.svg
:img-alt:

Tell two frequencies apart with a 1D CNN.
:::

:::{grid-item-card} Segmentation
:link: segmentation
:link-type: doc
:img-top: /images/segmentation.svg
:img-alt:

Find the area of an object, pixel by pixel.
:::

:::{grid-item-card} Reconstruction
:link: reconstruction
:link-type: doc
:img-top: /images/reconstruction.svg
:img-alt:

Remove noise with an AutoEncoder.
:::

:::{grid-item-card} Conditional VAE
:link: conditional-vae
:link-type: doc
:img-top: /images/conditional-vae.svg
:img-alt:

Train a VAE with a loss that you define.
:::

:::{grid-item-card} Diffusion
:link: diffusion
:link-type: doc
:img-top: /images/diffusion.svg
:img-alt:

Generate signals from noise, with two models.
:::

:::{grid-item-card} Pretraining and distillation
:link: representation
:link-type: doc
:img-top: /images/representation.svg
:img-alt:

Learn without labels, then make the model smaller.
:::
::::

```{toctree}
:hidden:
:maxdepth: 1
components
signal-classification
segmentation
reconstruction
conditional-vae
diffusion
representation
```
