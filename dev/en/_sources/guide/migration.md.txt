# Upgrading

This page lists what changes for your code, the newest version first. If you skip versions, read every section from your version upwards, from the bottom to the top. To see the documentation of one version, select it in the menu at the top.

## From 1.0.0 to 1.1.0

Nothing has to change. `zae watch` shows a training as a screen in the terminal. See [watching a training](trainer.md#watching-a-training). MLflowLoggerAddon is the new recommended logger, and WandBLoggerAddon stays available. See [MLflow logging](addons.md#mlflow-logging). You can change the logger and still continue from an earlier resume.ckpt.

## From 0.10.0 to 1.0.0

| 0.10.0 | 1.0.0 | What to do |
| --- | --- | --- |
| `DynOPool` is deprecated | Removed. The import fails | Replace the name with `DynOPool1d`. Arguments and weights are the same |
| Closing (`c`) of MorphologicalLayer shortens or removes runs at the ends of a signal, and even windows move the result by one sample | These runs stay, and nothing moves | Calculate results of closing or even windows again. Opening with odd windows gives the same result. Old weights still load |
| MorphologicalLayer prints a message for unknown operations or a wrong number of windows | It warns, and still ignores them | Correct the arguments |
| `RunLengthCodec.sanitize` with `merge_closed=True` also changes the given RunList | The given RunList stays as it is | Use the returned RunList |
| After each epoch, only the results of `metric_on_epoch_end` stay on the screen, and nothing in the test mode | The mean of every logged number stays | Nothing. If a program reads these lines, adapt it |
| The line of an epoch and W&B name validation results `test_` | They name them `valid_`, in W&B for example `valid_loss` and `epoch/valid_acc`. Names in code stay the same | Update W&B charts, and programs that read these lines |
| Files and pipes receive the progress bar | They receive the line of each epoch, and one every 30 seconds within an epoch | Nothing |
| `run` keeps every output of a step until the epoch ends | It keeps them only if the trainer has its own `metric_on_epoch_end` or lifecycle add-on, and moves many of them to temporary files | If you read outputs from `log_train` or `log_test` after `run`, use `inference` or add `metric_on_epoch_end` |

## From 0.9.0 to 0.10.0

NumPy 2, pandas 3, Rich 15 and newer W&B clients can be installed. NumPy 1.26 and pandas 2 still work. pip may choose the new versions when you upgrade, so check your own code with them, or keep the former ones with `pip install "numpy<2" "pandas<3"`.

| 0.9.0 | 0.10.0 | What to do |
| --- | --- | --- |
| Files of a model from `torch.compile(model)` have names that start with `_orig_mod.` and do not fit the original model | Files have the names of the original model. Trainer reads the old and the new files, with or without compilation | If you load a new file without Trainer, load it into the original model, not into the compiled one |
| MultiGPUAddon silently trains a model without compilation if it was compiled with `model.compile()` | It warns | Use `torch.compile(model)` or torchrun |
| Inference with a mask in EncoderBase uses the inference path of PyTorch, which returns NaN for samples that are padding only | It uses scaled dot product attention, as training does. Such samples give finite values. Other results differ by rounding, up to about 1e-6 | Nothing |
| DynOPool returns a single value per channel and learns nothing. Its parameter is `ratio` | It computes the method of the paper and returns half the length at first. Its parameter is `alpha`, and `ratio` is `1 / alpha`. Old files load with a warning | Check that the following layers accept the new length, and train again |
| `DynOPool` | Deprecated and warns when it is created. It will be removed in 1.0.0 | Replace the name with `DynOPool1d`. Arguments and weights are the same |
| `zae doctor` ends with an error, and so does the script of `zae example` after training. The script also turns off the check of HTTPS certificates | Both work, and certificates are checked | Generate the script again. If you copied from it, remove the line with `ssl._create_unverified_context` from your own code |

## From 0.8.0 to 0.9.0

Your code keeps working: the calls stay the same. Several calculations were wrong, though, and now give other results. Look for "Train again" and "Calculate recorded scores again" in the table.

### New in 0.9.0

- [DimConverter](models.md) can derive the new weights from the old ones, and reports layers that it cannot convert
- `u2net` with the layers of the paper
- `reduction` and `placement` for SE-ResNet and CBAM-ResNet, and `max_pool` and `spatial_norm` for CBAM
- `act_layer` for the output of AutoEncoder and VAE
- `Acc(k=5)` for top-5 accuracy
- A page about [inputs, outputs and published architectures](architectures.md)
- PrecisionMixerAddon warns when it uses another precision than the preferred one

### What changes

| 0.8.0 | 0.9.0 | What to do |
| --- | --- | --- |
| Without `batch_first=True`, EncoderBase and DecoderBase compute attention between the samples of a batch. This includes TimeSeriesBert and `bert_base` | The first axis is the batch, as documented | Train models again that were trained without `batch_first=True`. To keep the former behavior, pass `batch_first=False` |
| `bert_base(pretrained=True)` gives other results than BERT: 8 instead of 12 heads, ReLU instead of GELU, a random pooler | It gives the results of Hugging Face transformers | Repeat fine-tuning |
| `unet_brain(pretrained=True)` keeps random biases | It gives the results of the original model | Nothing |
| TransformerBase uses `src_mask` for the encoder output in the decoder as well | Only for the encoder | Pass `memory_mask` if you need it |
| ConvBlock ignores `kernel_size` | It uses it | Pass 3 for the former size |
| SinusoidalPositionalEncoding, RotaryPositionalEncoding and BertBase fail on CUDA | They work | Nothing |
| CBAM1d changes its input tensor | It does not | Nothing |
| CBAM1d and `cbamresnet18` to `cbamresnet152` multiply the features by themselves before the attention, which removes their sign | They only multiply by the attention | Train again. Saved weights load, but were trained for the former calculation |
| DimConverter ignores `bias=False` and steps such as `1d -> 3d` | It follows them | See [models](models.md) for old checkpoints of converted models |
| `giou`, `IoU` and `GIoU` give wrong values for intervals that are separate or contain each other. BijectiveMetrix uses them too | They follow the definition. BijectiveMetrix counts the last sample of a run | Calculate recorded scores again |
| `miou` and `mIoU` leave out the highest class, and return nan if all labels are 0 | They average all classes that occur | Calculate recorded scores again |
| `loss.mse` returns a float, and `loss.GIoU` only takes integers | They return a tensor with a gradient | Call `.item()` for a float |
| `Acc` always counts scores as correct, for each label that is a valid class | It compares the highest score. `Acc(k=5)` gives top-5 | Calculate recorded scores again |
| CollateBase removes the batch axis of `y` for a batch of one sample | It keeps it | Remove your own workaround |
| UnifiedChunker returns a wrong number of `y` and `fn`, cuts the label of a single signal into pieces, and drops signals that are not longer than the overlap | It returns one of each for every chunk, and at least one padded chunk | Nothing |
| SignalScaler scales each time step across the batch. A single signal of shape (1, length) becomes 0 | It scales each signal to 0..1 | Train again |
| SignalFilter returns a batch with an additional axis, and filters it differently from single signals | The shape stays the same, and each signal is filtered on its own | Remove your own `squeeze(0)` |
| HotEncoder and `confusion_matrix` count the label -1 as the last class. `f_beta` uses `confusion_matrix` | With a warning, HotEncoder returns zeros for negative labels, and `confusion_matrix` leaves them out | Calculate recorded scores again if your labels contain -1 |
| BijectiveMetrix merges neighboring runs of different classes, and pairs the runs with the nearest start | It only merges runs of the same class, and pairs the runs with an IoU above 0.5 | Calculate recorded scores again |
| `loss.mse`, `metrics.mse`, `rms` and `giou` overflow or raise an error with some integer inputs, such as uint8 | They calculate the correct value | Calculate recorded scores again if your inputs had such types |
| `metrics.accuracy` returns one value per column for 2-D labels | It returns one value | Nothing |
| `ArcFaceLoss` and `soft_miou` can return nan or infinite gradients in half precision | They compute in float32 | Nothing |
| RotaryPositionalEncoding mixes up long positions after `model.half()` | It computes positions in float32 | Nothing |
| SE1d and CBAM1d ignore unknown arguments | They warn about them | Correct the name of the argument |
| `CNNBase.zero_initializer` sets the output of UNetBlock to 0, which then hardly trains | It leaves out blocks without a shortcut | Nothing |
| `Trainer.get_loss_history` also contains outputs and all other values of a step | It contains the losses only | Read other values from `log_train` and `log_test` |
| Rarely, a run with SignalHandlerAddon, also together with MultiGPUAddon, hangs or raises an error after Ctrl+C if its loader starts workers with `spawn` or `forkserver` | Workers ignore Ctrl+C, and the main process ends them | Nothing |
| Rarely, a process that torchrun started for CPUs aborts after a complete run with MultiGPUAddon | It waits briefly before it ends, which prevents this | Nothing |
| The DDPM example does not train, limits the predicted noise to 0..1 and samples with the first prediction only | It trains and samples | Train again |

## From 0.7.6 to 0.8.0

This page lists what changes for code written for release 0.7.6 when you upgrade to 0.8.0.

Task subclasses with `train_step` and `test_step`, `Trainer.add_on(...)` and custom AddOnBase classes keep working. In a comparison on CPU, both versions gave identical weights, best models and learning rates for training scripts without the features marked below.

### What you may have to change

| 0.7.6 | 0.8.0 | What to do |
| --- | --- | --- |
| Python >=3.10 | Python 3.11.5 or later, or 3.12 | Upgrade Python |
| Any PyTorch version | PyTorch 2.13 or later | Upgrade PyTorch |
| optimizer.zae and scheduler.zae are pickle files | Safe tensor files | Load your own old files once with `trainer.load_state(allow_legacy_pickle=True)`, then call `trainer.save_state()` |
| NeptuneLoggerAddon | Removed, the service shut down | Use WandBLoggerAddon or a LifecycleAddon |
| The W&B run opens with the trainer | It opens in `run` and closes when `run` ends | Use `trainer.web_logger` only after `run` has started |
| W&B gives training and validation the same names | Validation values start with `test_`, epoch results with `epoch/` | Update W&B charts |
| Other keys in `web_logger` are ignored | They raise ValueError | Pass only `wandb` |
| PrecisionMixerAddon fails on CPU | `auto` uses fp32, and `bf16` is available | Nothing |
| An unsupported precision is accepted | It raises ValueError | Use `auto`, or a list with a fallback |
| An add-on can be installed twice | It raises AddOnError | Install each add-on once |
| `run` in test mode also processes `valid_loader` | It only processes `loader` | Call `run` once per loader |
| MultiGPUAddon validates on repeated samples and per-process metrics | Validation is exact, metrics cover all processes | Nothing |
| MultiGPUAddon always shuffles training data | It follows the `shuffle` setting of your loader | Set `shuffle=True` |
| MultiGPUAddon does not return progress, logs and metrics | They are copied back into your trainer, with the model and optimizer | Nothing |
| MultiGPUAddon uses port 12355 | It uses a temporary file instead | Remove `init_method` |
| SchedulerChain runs one step ahead and exceeds the peak of the warm-up | It follows the exact schedule, so learning rates differ. For example, three warm-up steps to 0.1 give 0.033, 0.067, 0.1 instead of 0.067, 0.1, 0.133 | Compare your results again |
| PrecisionMixerAddon ignores `gradient_clip` | It clips the unscaled gradients | Check the value you pass |
| `bf16` and `auto` compute in float16 | They compute in bfloat16 where the GPU supports it | Use `fp16` for the former type |
| `apply_weights()` without a file keeps the current weights | It restores the best weights | Remove the call if you want the last weights |
| `weight_buffer["weight"]` has an entry per improvement | It only holds the best weights | Nothing |
| A NaN loss can become the best loss | It never does | Nothing |
| `dilation` of CNNBase and AutoEncoder is ignored, and BasicBlock and Bottleneck fail with it | It is applied in every block. Weight shapes stay the same, but outputs change | Pass 1 for models trained with 0.7.6 |
| AutoEncoder needs exactly four stages, and skip connections need UNetBlock | Any number of stages and any [block](models.md) work | Nothing |
| The bottleneck of AutoEncoder ignores `groups` and `norm_layer` | It uses them | Models saved with other values than the defaults do not load. Train them again |
| `encoder.fc` of AutoEncoder is trainable, although it does not affect the output | It is frozen, because distributed training would fail | Before you use the encoder as a classifier, call `model.encoder.fc.requires_grad_(True)`. Do the same before creating the optimizer if you load an old optimizer state that only covers trainable parameters |
| Subclasses of AutoEncoder collect features in `feature_vectors` | That still works. `encode` and `decode` are simpler | See [models](models.md) |
| `resnet50(pretrained=True)` and the other ResNets fail with recent torchvision, or keep random biases and give other results than torchvision | They load and give the results of torchvision | Nothing |
| Epochs without data count | They do not | Nothing |

Never use `allow_legacy_pickle=True` for files that you did not create yourself. Loading them can run code.

### Overriding run_batch

PrecisionMixerAddon no longer replaces `run_batch`. It works inside it. If your trainer overrides `run_batch` without calling `super().run_batch(...)`, it gets no mixed precision, and it has to count its steps itself.

Move the custom part into `train_step` where possible.

### Custom add-ons

Existing add-ons work without changes. They are not checked for conflicts until they declare an [AddOnSpec](../api/trainer/AddOnSpec).

```python
class MyAddon(AddOnBase):
    addon_spec = AddOnSpec("my_project.my_addon")
```

If an add-on only reacts to events, a [LifecycleAddon](../api/trainer/LifecycleAddon) is simpler, because it needs no wrapped class. It also cleans up after errors.

Before:

```python
class PrintLoss(AddOnBase):
    @classmethod
    def apply(cls, base_cls):
        class Printing(base_cls):
            def logging(self, step_dict):
                super().logging(step_dict)
                print(step_dict["loss"].item())

        return Printing
```

After:

```python
class PrintLoss(LifecycleAddon):
    addon_spec = AddOnSpec("my_project.print_loss")

    def on_batch_end(self, trainer, context):
        print(context.metrics["loss"])
```

See the [add-on guide](addons.md) for all hooks.

### New in 0.8.0

- Resumable training with `checkpoint_every` and `load_checkpoint`
- Safe stop on Ctrl+C and SIGTERM with SignalHandlerAddon
- Checked and ordered add-on combinations
- `scheduler` is optional

The following example combines them.

```{literalinclude} /examples/resumable_training.py
:language: python
```
