# Add-ons

A task subclass should not have to implement checkpoint writing, precision handling, distributed processes or metrics delivery from scratch. Add-ons extend the training class while task-specific methods remain in the subclass.

`Trainer.add_on(*classes)` returns a new class, not a Trainer instance. A concrete task subclass can be extended before instantiation. The legacy [AddOnBase](../api/trainer/AddOnBase) contract uses apply to return a wrapped subclass.

| Component | Role | Current limitation |
| --- | --- | --- |
| [StateManagerAddon](../api/trainer/StateManagerAddon) | Best model export and resumable checkpoints | Resumes from the end of an epoch only |
| [PrecisionMixerAddon](../api/trainer/PrecisionMixerAddon) | Precision execution | Tested on CPU and one CUDA GPU. On two GPUs, fp32 and fp16 are tested, bf16 is not |
| [MultiGPUAddon](../api/trainer/MultiGPUAddon) | One process per device | Tested with two processes on the CPU and on two GPUs of one Linux machine. More GPUs and several machines are not tested |
| [MLflowLoggerAddon](../api/trainer/MLflowLoggerAddon) | [MLflow logging](#mlflow-logging), recommended | Needs the mlflow extra. Tested with a local file and a local server |
| [WandBLoggerAddon](../api/trainer/WandBLoggerAddon) | W&B logging | Needs the web_log extra. Tested offline, not against the service |
| [SignalHandlerAddon](../api/trainer/SignalHandlerAddon) | Safe stop on Ctrl+C and SIGTERM | Several processes need MultiGPUAddon |
| [WatchAddon](../api/trainer/WatchAddon) | Records a run for [zae watch](trainer.md#watching-a-training) | Shows runs of the same computer only |

## Saving and resuming

StateManagerAddon writes two kinds of files to `save_path`.

| File | Written | Purpose |
| --- | --- | --- |
| model.ckpt or model.safetensor, optimizer.zae, scheduler.zae | When the loss improves | Best model |
| resume.ckpt | Every `checkpoint_every` completed epochs. The default 0 turns it off | Continue training |

To continue, build the trainer as before and load the checkpoint. `run` counts additional epochs, so pass only the remaining ones.

```python
MyTrainer = Trainer.add_on(StateManagerAddon)
trainer = MyTrainer(model, device, "train", optimizer, scheduler, save_path="./checkpoints", checkpoint_every=1)
if os.path.exists("./checkpoints/resume.ckpt"):
    trainer.load_checkpoint()
trainer.run(total_epochs - trainer.progress_checker.completed_epochs, train_loader, valid_loader)
```

- The checkpoint holds the model, optimizer, scheduler, fp16 scaler, progress, best loss, random states and lifecycle add-on states.
- Training always continues from the end of a saved epoch. Work done after it is repeated.
- Results match an uninterrupted run only if your model, data and operations are deterministic. The state of a DataLoader's own generator and of persistent workers is not saved.
- A file that is damaged, unsafe or made for a different setup raises [CheckpointError](../api/trainer/CheckpointError), and the trainer stays unchanged. There is no partial restore. Use `apply_weights(filename)` to load only the model, from this file or from model.ckpt.
- `save_checkpoint()` writes a checkpoint between two runs. It raises CheckpointError if the last run was stopped or failed inside an epoch, so that a good file is not replaced by an unfinished epoch.
- With `checkpoint_every` above 1, epochs are repeated after resuming. If their results differ, they may replace a better model.ckpt that was written before the interruption.
- An interrupted write keeps the previous file. It may leave a `.tmp` file, which you can delete.
- You can add, remove or change loggers and WatchAddon when you continue. Other add-ons with a state have to be the same, unless you use `load_checkpoint(strict=False)`.
- Custom scheduler and add-on states may only contain tensors, numbers, strings, lists and dicts.
- With MultiGPUAddon, rank 0 writes one file that contains the random states of all processes. You can resume with another number of processes, but the results then differ. The states of lifecycle add-ons come from rank 0 only.

## Stopping safely

SignalHandlerAddon turns Ctrl+C and SIGTERM into a safe stop. Combine it with `checkpoint_every` to continue later.

```python
MyTrainer = Trainer.add_on(SignalHandlerAddon, StateManagerAddon)
trainer = MyTrainer(model, device, "train", optimizer, save_path="./checkpoints", checkpoint_every=1)
trainer.run(10, train_loader)
if trainer.stop_reason:
    sys.exit(1)
```

- The first signal ends the run before its next batch. `run` then returns normally, so check `trainer.stop_reason`. It is None if no stop was requested.
- A second signal gets its original handling. Ctrl+C then raises KeyboardInterrupt.
- The unfinished epoch is not saved. Training continues from the last saved epoch.
- SIGKILL, power loss and forced termination on Windows cannot be handled. The last completely written checkpoint remains.

## Training on several GPUs

MultiGPUAddon runs one process per device. Pass the devices and call `run` as usual:

```python
if __name__ == "__main__":
    MyTrainer = Task.add_on(MultiGPUAddon, StateManagerAddon)
    devices = [torch.device("cuda:0"), torch.device("cuda:1")]
    trainer = MyTrainer(model, devices, "train", optimizer, save_path="./checkpoints")
    trainer.run(10, train_loader, valid_loader)
```

`run` starts the processes and copies the model, optimizer, progress, logs and metrics back into this trainer. `Task` and everything it uses must be defined at the top level of a module. Keep `if __name__ == "__main__":`, because each process imports your script again.

You can also start the script with `torchrun --nproc-per-node=2 train.py`. Pass `torch.device("cuda")`, and every process uses its own GPU. This also works for classes defined in functions, and on several machines, which is not tested. torchrun of PyTorch 2.13 does not start on Windows, because that build lacks libuv. Use `run` as above there.

Every process that torchrun started must begin with the same progress, best loss and learning rate. To resume, all of them load the same resume.ckpt. On several computers, copy the file or use a shared directory, because only rank 0 writes it. Different states raise ValueError.

- The batch size counts per process. Two processes with batch size 16 train like one with 32.
- Training data is divided evenly and repeats a few samples if necessary. Validation batches are never repeated.
- `metric_on_epoch_end` runs on rank 0 with the logs of all processes. If it is overridden, the outputs of all processes are collected in the main memory of rank 0, so return only what it needs.
- The model is wrapped in DDP. Use `self.model.module` in `train_step` to reach its attributes.
- All processes stop together after a signal or a stop request. If one fails, all end, and `run` raises its error.
- Files and the logs of MLflow and W&B are written by rank 0 only.
- On Windows, gradients are averaged in CPU memory, because PyTorch 2.13 crashes when it sums CUDA tensors there. This is slower. `find_unused_parameters`, `static_graph` and SyncBatchNorm are rejected on Windows with CUDA. Use Linux for them.
- Loaders with a custom sampler, batch sampler or IterableDataset are rejected. Start the script with torchrun and use a DistributedSampler for them.
- A DistributedSampler works in both ways. `run` corrects its rank and number of processes, unless it is a subclass, which needs torchrun.
- Loss histories and the `consumed_batches` counter cover rank 0 only. The logs and metrics of an epoch cover all processes.
- Optimizer hooks must be defined at the top level of a module, because they are sent to the processes.

### Models that do not fit on one GPU

By default, every GPU holds the whole model. With `strategy="fsdp"`, each GPU holds only its part of the parameters, gradients and optimizer states (FSDP2 of PyTorch). Layers are completed one after another when they are needed. This saves memory, but takes more communication, so keep the default if the model fits.

```python
trainer = MyTrainer(model, devices, "train", optimizer, strategy="fsdp", save_path="./checkpoints")
```

Create the model on the CPU. Results equal those of the default up to rounding, and all files contain the whole model. You can resume with either strategy, or on one device.

- By default, the elements of `ModuleList` and `Sequential` that contain further modules are completed one by one. This fits the models of this package. For others, name the classes, such as `fsdp_layers=[MyBlock]`. If the model has no such layers, it is completed at once, and only the optimizer states and gradients save memory.
- Call `self.model(x)` in your steps, not other methods of the model. There is no `.module`.
- Every process keeps the whole model and its optimizer state in CPU memory. After training, the model is on the CPU, and `inference` runs there. To evaluate on the GPUs, call `run` with the mode `test`.
- Call `save_model` on every process if you use it in a hook. Models from `torch.compile` train without compilation.
- CUDA needs NCCL, so this does not work on Windows with GPUs. It is tested with two CPU processes, but not on GPUs yet.

```{versionadded} 0.10.0
`strategy`, `fsdp_layers` and `fsdp_options`.
```

### Check your computer

```bash
zae doctor --distributed
```

It trains small models with two processes, on the CPU and on your GPUs, and tells whether a failure comes from PyTorch or from zae-engine. With a single GPU, both processes share it, so communication between GPUs is not checked.

(mlflow-logging)=
## MLflow logging

MLflow is the recommended logger. It is free, and needs neither an account nor a server.

```bash
pip install "zae-engine[mlflow]"
```

```python
from zae_engine.trainer.addons import MLflowLoggerAddon

trainer = MyTrainer.add_on(MLflowLoggerAddon)(model=model, device="cuda", mode="train", optimizer=optimizer)
trainer.set_mlflow(experiment="mnist")
trainer.run(10, loader, valid_loader)
```

Results go to the file `mlflow.db` in the current directory. To see them in the browser, run this command in the same directory and open `http://127.0.0.1:5000`:

```bash
mlflow ui
```

Select "Model training" at the top left, then your experiment and a run. The charts are under "Model metrics".

The model, optimizer, learning rate and batch size are logged as well. `set_mlflow` is optional, and so are its arguments:

| Argument | Meaning |
| --- | --- |
| `experiment="mnist"` | Name of the project, which groups its runs |
| `run_name="first try"` | Name of this training. MLflow invents one by default |
| `hparams={"dropout": 0.1}` | More values to compare runs by |
| `tracking_uri="http://host:5000"` | Use a server instead of the file. The environment variable `MLFLOW_TRACKING_URI` does the same |

| Name in MLflow | Value | Step |
| --- | --- | --- |
| `loss`, `valid_loss`, `test_loss` | Batches of training, validation and the separate test mode | Processed batches |
| `epoch/train_loss`, `epoch/valid_loss` | Mean of an epoch, and results of `metric_on_epoch_end` | Epoch |

- The values are sent in the background. If the server does not answer, training continues and the values are sent later. At the end of `run`, the add-on waits up to one minute without an answer, and then warns how many values are missing.
- Up to the 1000th batch, every batch is logged, then the mean of 2 batches up to the 2000th, and so on. So a million batches give about 7,500 points, or 2 MB for each metric. The means of an epoch always cover all batches.
- Later `run` calls and training resumed from a checkpoint continue the same MLflow run. Steps that are repeated after a resume appear twice, and hyperparameters keep their first value.
- If the server cannot be reached at the start, `run` raises an error after less than a minute and the training does not begin.
- MLflow has one address for the whole program. So `tracking_uri` also applies to trainers that you run later without an address of their own.
- In your steps, functions such as `mlflow.log_artifact` write to the same run.
- MLflow sends anonymous usage data to its developers. `MLFLOW_DISABLE_TELEMETRY=true` turns this off.

```{versionadded} 1.1.0
```

## W&B logging

`set_wandb` turns logging on. It takes the arguments of `wandb.init`:

```python
trainer = MyTrainer.add_on(WandBLoggerAddon)(model=model, device="cuda", mode="train", optimizer=optimizer)
trainer.set_wandb(project="mnist")
```

The former argument `web_logger={"wandb": {...}}` of the trainer still works.

- The W&B run opens when `run` starts and closes when it ends. After an error it is marked as failed.
- Training scalars keep their names. Validation scalars start with `valid_`, results of completed epochs with `epoch/`.
- Later `run` calls and training resumed from a checkpoint continue the same W&B run.
- `trainer.web_logger` is available once `run` has started.

```{versionadded} 1.1.0
`set_wandb`.
```

```{versionchanged} 1.0.0
Validation values start with `valid_`. Before, they started with `test_`.
```

```{versionchanged} 0.8.0
Before, `trainer.web_logger` was created together with the trainer.
```

## Mixed precision

PrecisionMixerAddon selects a mode by itself. To use another one, call `set_precision` before `run`, and before `load_checkpoint` if you continue a training:

```python
trainer = MyTrainer.add_on(PrecisionMixerAddon)(model=model, device="cuda", mode="train", optimizer=optimizer)
trainer.set_precision("bf16")
```

The argument `precision="bf16"` of the trainer does the same.

| Value | Behavior |
| --- | --- |
| auto | On CUDA, bf16 if every device supports it natively, otherwise fp16. On CPU, fp32 |
| fp32 | No autocast |
| fp16 | Autocast with gradient scaling. CUDA only |
| bf16 | Autocast without scaling. CPU, or CUDA with native support |
| list | First supported entry, for example `["bf16", "fp16"]` |

An unsupported mode raises ValueError instead of running at another precision. `trainer.active_precision` shows the mode in use. If `auto` or a list falls back, for example to fp16 on a GPU without native bf16, a warning is logged. With fp16, clipping uses unscaled gradients. An update skipped by overflow does not advance a batch scheduler or `optimizer_updates`. The first few fp16 updates are often skipped while the scale settles.

```{versionadded} 1.1.0
`set_precision`.
```

```{versionchanged} 0.9.0
The warning about a fallback is new.
```

## Lifecycle add-ons

Use [LifecycleAddon](../api/trainer/LifecycleAddon) when an add-on only needs to react to training events. Use AddOnBase when it must override Trainer methods. Both can be combined in one `add_on` call.

```{versionadded} 0.8.0
LifecycleAddon.
```

| Hook | When it runs |
| --- | --- |
| on_start | Once, before the first epoch |
| on_epoch_start | Before each pass over the main loader |
| on_batch_end | After each logged batch, including validation |
| on_epoch_commit | After validation, the epoch scheduler, the progress update and check_better |
| on_stop | Once, when a run with a stop request ends without an error |
| on_error | When the run fails. The exception is raised again |
| cleanup | Once, in reverse order, for every add-on whose on_start succeeded |

- Hooks receive the trainer and a read-only [TrainingContext](../api/trainer/TrainingContext). They return None or a [HookResult](../api/trainer/HookResult).
- A stop takes effect before the next nonempty batch. If training or validation batches remain, that epoch is not committed. `trainer.request_stop(reason)` does the same from outside a hook and only sets a flag.
- Payloads are typed, stored under the add-on ID and discarded when the next run starts.
- Keyword-only parameters of the add-on's `__init__` become arguments of the extended Trainer.
- `trainer.addon_state_dict()` and `trainer.load_addon_state_dict(states)` handle versioned add-on state. Resumable checkpoints include it.
- Direct `run_epoch`, `run_batch` and `inference` calls emit no events.

```{literalinclude} /examples/lifecycle_addon.py
:language: python
```

## Combining add-ons

[AddOnSpec](../api/trainer/AddOnSpec) declares how an add-on relates to others. `add_on` checks these declarations before applying anything and raises [AddOnError](../api/trainer/AddOnError) if:

- the same add-on is installed twice
- a required capability has no provider, or a used one has several
- two add-ons offer a capability that one of them marks as exclusive
- two add-ons are declared to conflict
- the declared order is circular

Providers are placed before the add-ons that use them, and `before` and `after` are followed. Otherwise your order is kept. Preview the result with `AddOnMerger(MyTrainer).resolve(A, B)`.

Later `add_on` calls are checked against installed add-ons but cannot move them. If a new add-on has to come first, pass all of them in one call.

The order means two different things:

| Kind | Order |
| --- | --- |
| Method overrides | The add-on applied last is outermost. Its override runs first and reaches the others through `super()` |
| Lifecycle hooks | The add-on applied first runs first. Only cleanup runs in reverse |

## Current limits

Add-ons without an AddOnSpec, and overrides that skip `super()`, can still interfere without an error.

```{versionremoved} 0.8.0
NeptuneLoggerAddon, because the Neptune service shut down in March 2026. Use WandBLoggerAddon or a custom LifecycleAddon instead.
```
