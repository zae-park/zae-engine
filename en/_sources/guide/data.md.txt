# Data and preprocessing

A dataset defines one sample; a collator defines how samples are transformed and assembled into a batch. This separation is useful when experimenting with different input and label representations.

[CollateBase](../api/data/CollateBase) takes records represented as dictionaries, applies registered functions in sequence to each sample, then stacks the designated keys. Configure x_key, y_key and aux_key to match your task. Labels keep their batch axis, but their other axes of size 1 are removed.

Use `DataLoader(..., collate_fn=collate)` to integrate with PyTorch, or call the collator directly to verify the output shape. Use [ParquetDataset](../api/data/ParquetDataset) when a compatible parquet data source is needed; inspect the schema and constructor first.

The [component tutorial](../tutorials/components) demonstrates composing normalized inputs and scalar labels.

Compare the label contracts in [signal classification](../tutorials/signal-classification), [segmentation](../tutorials/segmentation) and [reconstruction](../tutorials/reconstruction). The shape of the target follows the research task, not the name of the model.

```{versionchanged} 0.9.0
Corrected results of SignalScaler, SignalFilter and UnifiedChunker differ from older versions. See [upgrading](migration.md).
```
