# Losses and metrics

Losses optimize model parameters; metrics describe prediction quality. A metric need not be differentiable, and a loss is not necessarily the best summary of research performance.

- Classification: use a task-appropriate differentiable loss and evaluate [accuracy](../api/objectives/accuracy) or [f_beta](../api/objectives/f_beta) on predicted labels.
- Segmentation: evaluate labels with [miou](../api/objectives/miou). It averages the classes that occur in the prediction or the target of a sample, including class 0. Train with [soft_miou](../api/objectives/soft_miou), which takes probabilities.
- Intervals: train with [GIoU](../api/objectives/GIoU). Pass pairs of start and end, and add 1 if the end is the index of the last sample. The loss IoU has no gradient for intervals that do not overlap.
- Learning without labels, or from another model: train with [nt_xent](../api/objectives/nt_xent) or [distillation](../api/objectives/distillation). See [the tutorial](../tutorials/representation.md).
- Signals and reconstruction: inspect [rms](../api/objectives/rms), [signal_to_noise](../api/objectives/signal_to_noise), and [mse](../api/objectives/mse), including their axes and units. `metrics.mse` returns a float, and `loss.mse` a tensor with a gradient.

The functions are independent of Trainer. Avoid averaging already-averaged batch metrics when batch sizes differ. For evaluation across a dataset, accumulate the needed predictions/targets or counts before aggregating.

```{versionchanged} 0.9.0
Corrected results of `miou`, `f_beta`, `GIoU` and others differ from older versions. See [upgrading](migration.md) before you compare scores.
```
