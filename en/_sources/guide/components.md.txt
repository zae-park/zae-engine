# Layers, schedulers and operations

Reusable components can be composed directly into a PyTorch experiment.

- [BasicBlock](../api/components/BasicBlock) and [Bottleneck](../api/components/Bottleneck) are residual blocks; [SE1d](../api/components/SE1d) and [CBAM1d](../api/components/CBAM1d) are attention components.
- [WarmUpScheduler](../api/schedulers/WarmUpScheduler), [CosineAnnealingScheduler](../api/schedulers/CosineAnnealingScheduler) and [SchedulerChain](../api/schedulers/SchedulerChain) operate on an optimizer. Match total_iters to the selected update or epoch policy, and test the actual learning rate sequence.
- [RunLengthCodec](../api/operations/RunLengthCodec) and [arg_nearest](../api/operations/arg_nearest) support postprocessing and indexing tasks.

SchedulerChain preserves the initial rate at automatic segment transitions and holds the final rate on exhaustion. Record the package version and the schedule settings of an experiment.

```{versionchanged} 0.8.0
SchedulerChain follows the exact schedule, so older experiments can get another sequence of learning rates.
```
