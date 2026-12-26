# Compose independent components

Not every experiment needs Trainer. The example applies per-sample normalization with CollateBase, constructs a small CNN using a reusable BasicBlock, and evaluates the resulting class predictions using accuracy.

```{literalinclude} /examples/components.py
:language: python
```

Save as `components.py` and run `python components.py`. The assertions verify the batched input shape, normalization, output shape and metric range. The model is deliberately untrained; this is a composition smoke test, not a performance benchmark.

Read [models](../guide/models), [data](../guide/data), and [losses and metrics](../guide/objectives) for customization.
