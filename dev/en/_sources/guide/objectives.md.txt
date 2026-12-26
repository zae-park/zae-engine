# Losses and metrics

Losses optimize model parameters; metrics describe prediction quality. A metric need not be differentiable, and a loss is not necessarily the best summary of research performance.

- Classification: use a task-appropriate differentiable loss and evaluate [accuracy](../api/objectives/accuracy) or [f_beta](../api/objectives/f_beta) on predicted labels.
- Segmentation: review [miou](../api/objectives/miou) input labels and empty-class handling before relying on it.
- Signals and reconstruction: inspect [rms](../api/objectives/rms), [signal_to_noise](../api/objectives/signal_to_noise), and [mse](../api/objectives/mse), including their axes and units.

The functions are independent of Trainer. Avoid averaging already-averaged batch metrics when batch sizes differ. For evaluation across a dataset, accumulate the needed predictions/targets or counts before aggregating.
