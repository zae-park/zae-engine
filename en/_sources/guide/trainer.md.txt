# Trainer

## Why subclass?

Different tasks return different signals: classification may log logits and class IDs, segmentation may log masks, and reconstruction may compare a prediction with a clean target. Those decisions belong to the experiment, not to the optimizer loop.

Implement `train_step(batch)` and `test_step(batch)` in a subclass of [Trainer](../api/trainer/Trainer). Return a dictionary containing a differentiable scalar `loss` for training, with additional tensor outputs for logging if needed. Do not call backward or optimizer.step inside the task step.

```text
batch → device transfer → task-specific forward and loss
      → backward → clipping → optimizer update → scheduling → logging
```

Evaluation uses test_step without gradient updates. A validation loader is optional; use torch.device rather than a bare device string.

## Progress and scheduling

[ProgressChecker](../api/trainer/ProgressChecker) distinguishes completed nonempty training epochs, successfully logged batches (including evaluation), and successful optimizer updates. Batch scheduling follows successful updates; epoch scheduling follows completed nonempty training passes, even when an update is skipped. An empty pass does not commit an epoch.

```{versionchanged} 0.8.0
ProgressChecker counts epochs, batches and updates separately.
```

A run_batch or run_epoch override bypassing super owns the omitted hooks and bookkeeping. PrecisionMixerAddon uses the same hooks. MultiGPUAddon divides the data and coordinates the processes around them. See the [add-on guide](addons.md) for saving and resuming.

See [the runnable CPU quickstart](../getting-started/quickstart) for the complete task subclass.
