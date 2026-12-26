# zae-engine

**Composable tools for AI research with PyTorch.**

Specify the task, reuse the engineering components, and keep control of your experiments. Use an entire training workflow or just the model, data, loss, metric, and scheduler components you need.

```bash
pip install zae-engine
```

The published PyPI package and this documentation checkout may differ. Read [installation and version selection](getting-started/install) before running examples.

<div class="zae-home-grid">
<a href="getting-started/index.html"><strong>Getting started</strong>Install, choose an environment, and run your first experiment.</a>
<a href="guide/index.html"><strong>User guide</strong>Understand and combine the reusable components.</a>
<a href="tutorials/index.html"><strong>Tutorials</strong>Run small, self-contained research examples.</a>
<a href="api/index.html"><strong>API reference</strong>Find signatures, parameters, and public import paths.</a>
</div>

## Design at a glance

- **Separate research from execution.** Implement task-specific forward/loss functions in a Trainer subclass instead of rebuilding the training loop.
- **Compose rather than replace.** Use model builders and optional add-ons with PyTorch modules you already own.
- **Use components independently.** A metric, collator, model, or scheduler does not require Trainer.
- **Verify claims.** The development roadmap distinguishes implemented behavior from unverified GPU, checkpoint, and deployment goals.

```{toctree}
:hidden:
:maxdepth: 2
getting-started/index
guide/index
tutorials/index
api/index
development/index
```
