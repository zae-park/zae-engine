# Reconstruct a corrupted input

For reconstruction the target is the clean observation itself, rather than a class or a spatial class ID. Pair a noisy image with its clean counterpart. The training objective is differentiable mean squared error; the evaluation metric is the independent [mse](../api/objectives/mse) function.

| Tensor | Shape | Meaning |
| --- | --- | --- |
| Noisy input | (B, 1, 32, 32) | Corrupted observation |
| Clean target | (B, 1, 32, 32) | Reference image |
| Reconstruction | (B, 1, 32, 32) | Estimated clean image |

Build an [AutoEncoder](../api/models/AutoEncoder) without skip connections using the existing four-stage contract. Its bottleneck currently assumes four stages; changing the stage count arbitrarily is outside this verified example. The sigmoid output is appropriate for the generated values in [0, 1].

```{literalinclude} /examples/reconstruction.py
:language: python
```

Save as `reconstruction.py` and run `python reconstruction.py`. It verifies six optimizer updates, changed weights, bounded reconstruction and finite MSE. Report both the corrupted-input MSE and reconstructed-output MSE on held-out images: the identity baseline is essential. Two epochs are only a smoke test and do not guarantee improvement; a higher reconstructed MSE means the model has not yet beaten the baseline.

For signal reconstruction use a shape-compatible 1D model and task-appropriate clean/noisy pairs, not an unverified conversion of this AutoEncoder. Preserve the distinction between differentiable training losses and detached evaluation metrics.
