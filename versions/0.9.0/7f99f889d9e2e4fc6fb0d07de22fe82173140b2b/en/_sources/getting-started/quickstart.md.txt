# First training experiment

A Trainer is an **abstract class**, not a ready-made classifier. Implement the task-specific forward/loss step; Trainer owns device transfer, backward propagation, optimizer updates, scheduling, validation mode, and logging.

This example uses deterministic synthetic binary labels, a linear PyTorch model, a training split, and a validation split. The CPU run performs exactly six optimizer updates over two completed epochs. It does not require a download or a GPU.

```{literalinclude} /examples/quickstart.py
:language: python
```

Save the complete example as `quickstart.py` and run `python quickstart.py`. The assertions check that model parameters changed and that progress matches the actual updates. No particular accuracy is promised on synthetic data.

Next, read [Trainer](../guide/trainer) and [independent components](../tutorials/components).
