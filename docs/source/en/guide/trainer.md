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

## Output during training

In a terminal or notebook, a progress bar shows the current means of all numbers that a step returns. After each epoch, one line with the results stays:

```text
Epoch 1/3 | train_loss: 1.4011, train_acc: 0.2917 | valid_loss: 1.3242, valid_acc: 0.3125
```

- `valid_` is the validation after each epoch, `test_` a separate run in the test mode. In code, both are named test, as in `test_step` and `test_metrics`.
- Results of `metric_on_epoch_end` appear in the same line, and replace a mean with the same name.
- Prints and warnings appear above the bar, and `input()` and `breakpoint()` work during training.
- Files, pipes and CI logs get no bar. They receive the line of each epoch, and one every 30 seconds within an epoch.
- Airflow marks these lines as warnings or errors if a Python task writes them, because they go to stderr. Use `with contextlib.redirect_stderr(sys.stdout):` around `run` to avoid it.
- Numbers that a step returns stay in main memory until the epoch ends, and losses for the whole training, with 8 bytes each until you read `loss_history_train` or `get_loss_history()`.
- `log_bar=False` prints every batch instead of the bar.
- `trainer.set_log_every(100)` adds a line with the means of the last 100 batches, above the bar and in files. It replaces the lines of every 30 seconds and of every batch. Validation has its result only in the line of the epoch. With several GPUs, the means are those of the first one.

```text
Epoch 1/10 train 100/938 | loss: 0.8312, acc: 0.7540, LR: 1.000e-03
Epoch 1/10 train 200/938 | loss: 0.3907, acc: 0.8859, LR: 1.000e-03
```

```{versionadded} 1.1.0
`set_log_every`.
```

```{versionchanged} 1.0.0
The line of an epoch has the mean of every logged number, also in the test mode.
```

(watching-a-training)=
## Watching a training

`zae watch` shows a training as a screen in the terminal: charts of all numbers at the top, then the box `progress` with the current batch, and the box `log` with the latest output of the script.

```bash
zae watch python train.py
```

This starts the script in the background and opens the screen. Your script needs no changes. The training continues when you close the screen or lose the connection. Run `zae watch` in any terminal to see it again.

| Key | Effect |
| --- | --- |
| q | Close the screen. The training continues |
| ← → | Show other metrics |
| Enter | Enlarge one chart |
| t | Switch between epochs and steps |
| s | Stop the training after the current batch. Asks first |

Switch to English input first. An input method, such as the Korean one, keeps the keys to compose letters.

- Blue is training, orange is validation. ★ marks the best validation result of metrics whose name tells the direction, such as loss or accuracy.
- During the first epoch, the chart shows the recent batches instead. By steps, blue has the recent batches, and orange one point for the validation of each epoch.
- `zae watch --list` lists the recorded runs, and `zae watch --run NAME` shows one of them, also after it ended.
- `zae watch --split python train.py` keeps a shell below the charts. It needs tmux, which Windows does not have. Use a second window there.
- A stop does not save the unfinished epoch. Use StateManagerAddon with `checkpoint_every` to [continue later](addons.md#saving-and-resuming).
- Without a terminal, as in Airflow, cron or CI, there is no screen. The script then runs in the foreground with its usual output and exit code, and is recorded all the same. `zae watch` in a terminal of the same computer and user shows its charts.
- The script cannot ask for input in the background. Run it directly to use `breakpoint()`.

To start the training yourself, for example with `nohup`, set a variable or add [WatchAddon](../api/trainer/WatchAddon) to your Trainer:

```bash
ZAE_WATCH=1 nohup python train.py &
```

The records are text files in `~/.zae/watch`. Set `ZAE_WATCH_DIR` to use another directory. They contain the logged numbers and the output of scripts that `zae watch` started, and stay until you delete them.

```{versionadded} 1.1.0
```

## Trying a training first

`smoke` runs a few steps before a long training, and estimates time and memory of a whole epoch from them:

```python
trainer.smoke(loader, valid_loader)
trainer.run(10, loader, valid_loader)
```

```text
Smoke test
  Training     1,000 steps x 0.52 s = 8 min 40 s
  Validation   200 steps x 0.21 s = 42.0 s
  One epoch    about 9 min 22 s
  GPU memory   6.2 GB of 15.6 GB
  Main memory  210 MB more, 24.0 GB free
  Result       ready to train
```

- It tries 5 training and 2 validation steps. `steps=20` gives better estimates. The first step prepares caches, so it does not count for the time.
- An error, a loss that is not finite, or too little memory stops the script before the training starts.
- It restores the model, optimizer, scheduler, random states and logs. The training gives the same result as without `smoke`.
- Lifecycle add-ons do not start, so nothing is sent to MLflow or W&B and no checkpoint is saved.
- It cannot know about larger batches later in the epoch, other programs that use the GPU, or memory that `metric_on_epoch_end` needs for all outputs together.
- Changes that your steps make inside lists and other objects, and the state of data sets, are not restored.
- Training on several devices is not supported yet.

```{versionadded} 1.0.0
```

## Outputs and metrics of an epoch

Tensors that a step returns, such as `output`, are kept only if somebody can use them:

| Case | Outputs |
| --- | --- |
| `run` with your own `metric_on_epoch_end` or lifecycle add-on | Kept until the epoch ends. Above 256 MB they move to temporary files |
| `run` without them | Not kept |
| `inference`, and direct calls of `run_epoch` and `run_batch` | Kept |

- Numbers such as loss and accuracy are always kept.
- Moved outputs are still ordinary tensors in `log_train` and `log_test`. The system deletes the files when nothing uses them.
- `torch.cat(self.log_test["output"])` loads all of them into main memory again. Many metrics do not need that. This one keeps a small matrix per batch, and gives the same F1 score:

```python
def test_step(self, batch):
    x, y = batch
    output = self.model(x)
    matrix = confusion_matrix(y, output.argmax(1), num_classes=10)
    return {"loss": nn.functional.cross_entropy(output, y), "output_matrix": matrix}

def metric_on_epoch_end(self):
    if self.mode == "train":
        return {}
    matrix = sum(self.log_test["output_matrix"])
    return {"f1": f_beta_from_mat(matrix, beta=1.0, num_classes=10, average="macro").item()}
```

- Names that contain `output` do not appear in the progress bar.

```{versionchanged} 1.0.0
Before, all outputs stayed in main memory until the epoch ended.
```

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
