# Classify a one-dimensional signal

When the task is classification, each observation is a fixed-length signal and the target is one class ID, not a label for every time point. This example distinguishes two generated frequencies. There are 24 signals, balanced across two classes; 16 are used for training and eight for held-out validation.

| Tensor | Shape | Meaning |
| --- | --- | --- |
| Input | (B, 1, 128) | One channel, 128 samples |
| Target | (B,) | Integer class index |
| Logits | (B, 2) | Scores for two classes |

Build a [CNNBase](../api/models/CNNBase) with a [BasicBlock](../api/components/BasicBlock), then use [DimConverter](../api/models/DimConverter) to convert its supported 2D layers to 1D. By default, the converter creates fresh replacement layers. The [models guide](../guide/models.md) describes how to derive weights instead. Do not interpret this as pretrained weight transfer, parity with a 2D model, or support for every layer. Set the optimizer **after** conversion so that it owns the new parameters.

```{literalinclude} /examples/signal_classification.py
:language: python
```

Save as `signal_classification.py` and run `python signal_classification.py`. The assertions check the original and converted layer types, eight optimizer updates, parameter change, held-out logits and accuracy range. This is a structural and training smoke test, not a benchmark or a claim of ECG diagnostic performance.

In real studies, split by subject or acquisition before windowing to avoid leakage. Change the sample rate, length, class definition and preprocessing for the dataset rather than treating these synthetic frequencies as a clinical problem.
