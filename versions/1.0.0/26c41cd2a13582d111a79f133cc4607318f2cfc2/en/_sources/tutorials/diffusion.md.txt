# Diffusion

A diffusion model learns to remove noise from data, and generates new data from noise. [zae_engine.diffusion](../api/diffusion/NoiseScheduler) splits the method into parts that you can exchange:

| Part | What it does |
| --- | --- |
| [NoiseScheduler](../api/diffusion/NoiseScheduler) | Holds the amount of noise of each timestep, `linear` or `cosine` |
| [ForwardDiffusion](../api/diffusion/ForwardDiffusion) | Adds noise to a sample. It is a function for [CollateBase](../api/data/CollateBase) |
| A model | Takes `(x_t, t)` and returns the noise. [DDPM](../api/diffusion/DDPM) is a U-Net, but any module works |
| [DDPMTrainer](../api/diffusion/DDPMTrainer) | Trains the model to predict the noise |
| [sample](../api/diffusion/sample) | Generates data with DDPM or DDIM |

The example trains two models with the same data and method: a U-Net converted to 1D, and a small network of its own. The signals have shape (B, 1, 32). Images of shape (B, C, H, W) work the same way.

```{literalinclude} /examples/diffusion.py
:language: python
```

Run `python diffusion.py`. The data has a single frequency. The example checks that the generated signals have it too, but not whether they are as good as those of other models.

- The training uses 100 timesteps, and the sampling 10. `steps` needs `ddim=True`, because DDPM visits every timestep.
- With the `cosine` schedule and few steps, set `clip` to the largest absolute value of your data, for example `sample(..., clip=1.0)`. Otherwise small errors of the model grow without limit. A warning tells you when this can happen.
- Scale your data to about -1..1. The sampling starts from noise with a standard deviation of 1.
- To train with your own loss, inherit from DDPMTrainer and replace `train_step`.

```{versionadded} 0.10.0
Before, these classes were part of the example `zae_engine.examples.ddpm_mnist` and only took images. Importing them from there still works.
```
