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

## Compiling the model

Compile the model with [torch.compile](https://docs.pytorch.org/docs/stable/generated/torch.compile.html) before you give it to the trainer.

```python
model = torch.compile(model)
optimizer = torch.optim.AdamW(model.parameters())
trainer = MyTrainer(model, device, "train", optimizer)
```

Files from `save_model` and StateManagerAddon use the names of the original model. You can load them with or without compilation, and also continue a training that began the other way.

- The first batch takes longer, up to a minute or more. The default backend needs a C++ compiler on a CPU.
- Results can differ slightly in rounding. Dropout can draw other random numbers.
- With several GPUs, use `torch.compile(model)`. If a model was compiled in place with `model.compile()`, the processes that `run` starts train it without compilation, and MultiGPUAddon warns about it.
- To load a file without Trainer, load it into the original model, before `torch.compile`.

```{versionadded} 0.10.0
Files of compiled models fit the original model.
```

See [the runnable CPU quickstart](../getting-started/quickstart) for the complete task subclass.
