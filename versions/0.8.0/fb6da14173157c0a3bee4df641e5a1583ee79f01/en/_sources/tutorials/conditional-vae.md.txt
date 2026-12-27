# Customize a conditional variational autoencoder

A model architecture defines the tensors returned by a forward pass. The researcher defines the objective. This recipe combines the existing [VAE](../api/models/VAE) builder with a condition vector and a custom loss without relying on Trainer.

The images have shape (B, 1, 32, 32); one-hot conditions have shape (B, 2). The four-stage encoder produces 32 channels at 2 × 2 spatial resolution, so its explicit encoder_output_shape is [32, 2, 2]. The model returns the reconstruction plus the latent mean and log variance, both shaped (B, 8).

The example uses a mean-squared reconstruction term and a batch-averaged KL divergence toward a unit Gaussian. The 0.01 coefficient is an illustrative research choice, not a package default or literature benchmark.

```{literalinclude} /examples/conditional_vae.py
:language: python
```

Run `python conditional_vae.py`. The assertions validate the output contract, latent gradient, one optimizer step and missing-condition rejection. Reparameterization remains stochastic; a successful optimization step does not certify a generative model.

Modify condition encoding, latent width or the objective deliberately. If you change the number of stages or the block, adjust `encoder_output_shape`. General model conversion remains Phase 2 work. Deployment and validated diffusion/contrastive workflows remain Phase 3–4 work.
