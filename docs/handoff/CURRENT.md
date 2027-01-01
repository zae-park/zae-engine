# Outputs of an epoch, and Trainer.smoke (2027-01-01)

Branch: feat/smoke, started from dev `0bfb4eec`.

- run kept every output of every step in main memory until the epoch ended, although only metric_on_epoch_end and inference use them. DDPMTrainer would need about 37 GB per epoch for 50,000 images of 3x256x256. Now run keeps them only for an own metric_on_epoch_end or a lifecycle add-on of the user. Reading a value that was not kept warns and says what to do. The user decided against a setting for it.
- Kept outputs above 256 MB move to temporary files (OutputStore in _records.py). The lists then have tensors on a private memory map. The files have no name on Linux, and Windows deletes them with the last handle. Without disk space, or if the temporary directory is in main memory, they stay in main memory with a warning. MultiGPUAddon still collects the outputs of all ranks in the main memory of rank 0 at the end of an epoch.
- Trainer.smoke (_smoke.py) tries a few steps, estimates an epoch and restores everything in place. tests/trainer/test_smoke.py compares trainings with and without it. It raises for problems, so that the run in the next line does not start. Several devices are refused for now.
- Moving values to a device or the CPU no longer lists the attributes of each tensor, which took 55 microseconds each.

Next: measure non_blocking transfers and one combined copy of all logged values on a GPU before changing them.

---

# What Trainer keeps in memory (2027-01-01)

Branch: fix/trainer-memory, started from dev `dbec420f7`. zae_engine/trainer/_records.py has all parts.

- print_log took the mean of the whole epoch at every step: 20 ms per step after 5000 steps with two scalars. It now adds only new values. Changed, replaced or cleared lists are counted again, except if a value is replaced in the middle of a list. numpy still decides for values that have no simple sum.
- loss_history_train and loss_history_test store numbers until they are read, and are the same lists as before from then on. A million losses need 8 MB instead of about 630 MB. Other values than CPU scalars of one floating type use a list at once. The value stays in `__dict__`, so that copies, pickles of older versions and MultiGPUAddon work.
- A logged part of a larger CPU tensor is copied, unless the step logs enough of the larger one to need it anyway.
- Replacing the best weights still needs both copies for a moment. Overwriting them in place would leave mixed weights after an interruption.
- tests/trainer/test_records.py: 43 of 46 tests also pass with the former code. The other three check the improvements.

---

# Output of training and commands (2026-12-31)

Branch: feat/terminal-output, started from dev `d8385423`. Checked in an emulated terminal of 60 to 120 columns, not on Windows itself.

- By default, no loss stayed on the screen after an epoch, and the test mode showed nothing. The line of each epoch now has the mean of all logged numbers. `train_metrics`, `test_metrics` and what add-ons receive stay as they were.
- The display calls a validation pass valid, and only the separate test mode test. W&B uses the same names. test_step, test_metrics and the contexts of add-ons keep test for both, so that existing code works.
- zae_engine/trainer/_console.py decides between a live display and plain lines, and keeps prints, warnings, input() and breakpoint() apart from the bars. It replaces sys.stdout and sys.stderr during run, only in terminals. tqdm finds its bars by comparing streams, and asks for fileno() to measure the window, so both cases are handled there.
- zae doctor shows the versions and extras, explains a GPU that PyTorch does not use, and writes [OK] and [FAILED] where the encoding has no check mark. zae tree puts methods below their class. zae example asks before it replaces a file, if a person can answer.

---

# Independent review before 1.0.0 (2026-12-31)

Branch: fix/review-1.0.0, started from dev `3e288fb9`. Issue 100 is closed. Compared to 0.10.0, only the removal of DynOPool changes code there. The review compared the public API with its documentation, layers and models after copying, pickling and loading, metrics with scikit-learn, morphology with its definition, and resumed schedulers. All findings are older than this version:

- Closing of MorphologicalLayer eroded runs at the ends of a signal, and even windows moved the result. The signal now continues with zeros through both operations. In 3000 random cases against 0.10.0, opening with odd windows is equal, and closing with odd windows differs only at the ends. The former test compared shapes and sums only.
- The layer could not be pickled, which MultiGPUAddon needs to start processes. Its weights are not used anymore. They stay, so that files and optimizer states of whole models still fit.
- Wrong arguments of the layer warn instead of printing. They are no errors, because such code ran before.
- RunLengthCodec.sanitize changed the runs that it was given.
- The documentation says that merge_closed merges different classes, which the tests require.
- The package has a license, description and links for PyPI. README.md uses absolute links, because PyPI shows it too.

No GPU run in this review. Run the Kaggle workflow on dev before the release.

---

# Phase 5, preparation of 1.0.0 (2026-12-30)

Branch: feat/phase-5-1.0.0, started from dev `450086be`, which has the record of release 0.10.0.

- Issue 100 asks for examples like those of confusion_matrix on every page. Of the 86 public API pages, about 60 had none, and only one of the other examples ran as shown. Now all 85 have one with its imports and real output.
- tests/test_docstring_examples.py runs them, and fails for a new page without an example. Three are not run, with the reason in the test: MultiGPUAddon, WandBLoggerAddon and bert_base. export_onnx needs the onnx extra. The same file checks the imports of all READMEs.
- Wrong documentation that this showed: f_beta (0.75 instead of 0.80), the return values of example_ecg, two schedulers with the text of their base class, wrong imports or arguments in the READMEs of nn_night, data, operation and utils, and pip and poetry commands without "pip install" and "poetry add".
- Breaking: DynOPool is removed. Files with its weights still load into DynOPool1d. The version is 1.0.0.
- Installation to deployment was checked with release 0.10.0, see below.

Not changed, but seen: CollateBase needs `aux_key=[]` if the samples have no "aux". It removes axes of size 1 from y_key, so noise with one channel belongs into x_key. Both are in the examples now. wfdb announces that rdsamp and rdann end in its next major version, which the requirement excludes.

Next: merge into dev, an independent review, then the release of 1.0.0. The Pillow exception ends on 2027-01-25.

---

# Release 0.10.0 (2026-12-30)

Released from `7a2e9ee3`, a fast-forward of main to dev: PyPI, tag v0.10.0 and the stable documentation. The user approved that the push bypassed the rule of main that asks for a reviewed pull request.

- All gates of the release passed. The Release workflow does not wait for the GPU tests, so they ran on dev before the push: 295 passed, 19 skipped (two T4, no native bf16), run 52780657004. The run on main, 52794686427, had the same counts.
- The release job waited from 16:57 to 18:53 UTC for a runner of GitHub. It was cancelled and queued again once at 17:15, before it had started. Another job of the repository did not get a runner either. The cause is not known.
- A new environment with zae-engine[onnx] 0.10.0 from PyPI (Python 3.12, PyTorch 2.16.0, NumPy 2.6.0) passed all four zae commands, all 11 examples of the documentation and the ONNX export of resnet18 on the CPU.

Next: the first change on dev raises the version. Phase 5 prepares 1.0.0. The Pillow exception ends on 2027-01-25. Without a fixed Pillow release, later releases are blocked from then on.

---

# Review of 0.10.0 (2026-12-30)

Branch: fix/review-0.10.0, started from dev `3459a3d7`. Reviewed: everything since v0.9.0.

| Found | Fix |
| --- | --- |
| `zae doctor` always failed: a missing import and an option that click.echo does not have. Also in 0.8.0 and 0.9.0 | Works, also without setuptools, in files and in pipes with cp949 |
| The script of `zae example` failed after training, turned off the check of HTTPS certificates and applied softmax twice | All three fixed. Pixels are scaled to 0 to 1. The unused zae_cli/example_mpu_script.py, which did not start and had the same line, is removed |
| DDIM with few steps of the cosine schedule diverges | New option clip in sample and DDPMTrainer.generate, and a warning. Results without clip are unchanged |
| export_onnx lost the keys of dictionaries, and showed raw errors for float64 and bfloat16 | Keys are the default names, a mixed-up order fails, errors tell to export model.float() |

**Why the tests missed the commands.** tests/cli/main.py, modules/doctor.py and modules/tree_builder.py did not have names that pytest collects. They are renamed to test_*.py and corrected where they expected wrong things. tests/cli/test_commands.py runs every command in a process of its own, and the generated script with stand-in data.

**Clip, with a small network trained on sine waves, cosine, 1000 timesteps.** Mean distance to the nearest sine without and with clip: 14.2 and 0.015 (DDIM, 10 steps), 2.2 and 0.016 (50 steps), 0.16 and 0.021 (all steps), 0.024 and 0.021 (DDPM). The noise is computed again from the limited estimate. Without this, all steps of DDIM gave NaN.

**Passed in the review.** 1178 tests of v0.9.0 on the new code. 4 BERT tests failed because huggingface.co is blocked here. Checkpoints of 0.9.0, with and without torch.compile. Wheel with the extra onnx in a new environment (PyTorch 2.16, NumPy 2.6, pandas 3.1): training, export, ONNX Runtime. Export after FSDP2 training with two processes. Not checked: the real download of MNIST in the example, because openml.org is blocked here.

Merged to dev and released, see above.

---

# Research methods (2026-12-30)

Branch: feat/research-methods-0.10.0, started from dev `3ee95657`, which has the TFLite recipe.

**Closed issues.** Short training on the CPU with the 1797 digits of scikit-learn:

| Issue | Check | Result |
| --- | --- | --- |
| 152 DDPM | 39 epochs, 16x16 pixels, 200 timesteps | Loss 1.40 to 0.08. Mean distance to the nearest real image: 6.6 (DDPM), 8.2 (DDIM), 4.5 between real images, 20 for noise |
| 151 U2-Net | 51 updates on 32 images, all 7 outputs | IoU 0.98 on the same images. Generalization was not checked |
| 153 loss history | Losses of all epochs | 1131 values for 39 epochs of 29 batches |
| 157 mixed precision | PrecisionMixerAddon, in the GPU tests of earlier sections | Nothing new |

**Changes.**

- zae_engine/diffusion.py has the parts of examples/ddpm_mnist.py: NoiseScheduler, ForwardDiffusion, TimestepEmbedding, DDPM and DDPMTrainer. The example still offers these names, and only keeps the data set and the figure. With the same seed, old and new code give the same samples except for rounding.
- New: the function sample, which works without a trainer, for any model and shape, and with fewer steps for DDIM. ForwardDiffusion takes a key and any shape. DDPM can be converted to 1D. get_sigma works for timesteps on a GPU.
- zae_engine/loss/representation.py: nt_xent and distillation, in float32 at least.
- No classes for views, masks or a contrastive trainer: they are a few lines with CollateBase and train_step.

**Gate, independent composition.** docs/examples/diffusion.py trains a converted U-Net and a network of its own with one method. docs/examples/representation.py trains one kind of CNN with two methods. With 8 labels, a random encoder reached 0.47 to 0.72 in 8 seeds, the pretrained encoder and the smaller student 1.0. The CI runs both.

**GPU.** Kaggle, two T4, run 52741980104 on `14754908`: 295 passed, 19 skipped because a T4 has no native bf16. scripts/run_kaggle.py now includes tests/loss and tests/test_diffusion.py. The tests took 9 minutes, the whole run 41 with the wait for a machine and the installation.

Not checked: FID or other quality scores, large images, contrastive training on several GPUs (each process compares its own samples).

Next: Phase 5, or the release of 0.10.0. The Pillow exception ends on 2027-01-25.

---

# TFLite evaluation (2026-12-30)

Branch: feat/tflite-0.10.0, started from dev `3bf3ec73`, which has export_onnx. Only documentation changed.

Thirteen models with random weights, on the CPU: ResNet18, SE- and CBAM-ResNet18, unet_brain, u2net, 1D CNN, EncoderBase with and without a padding mask, Inv1d, Inv2d, SKConv1D, DynOPool1d, DynOPool2d.

| | litert-torch 0.12.0 (Google) | onnx2tf 2.6.9, from files of export_onnx |
| --- | --- | --- |
| Fixed size | 11 of 13. The 1D CNN fails because of padding="same" in Conv1d, Inv1d because of adaptive_max_pool1d | 13 of 13 |
| Largest difference from PyTorch | 2e-6 | 2e-6 |
| Dynamic batch size | None of 13 | 6 of 13 |
| Installation | 5.6 GB with PyTorch for CUDA, more than 100 packages. Its converter has no Windows wheel | 0.5 GB. Python 3.12 or newer, exact versions of numpy, onnx 1.20.1 (published vulnerabilities), protobuf, psutil and pytest |

- Decision: no extra and no function. The exact versions of onnx2tf conflict with ours, and litert-torch misses the 1D CNN. The guide has a recipe with a separate environment and a comparison of results.
- Not checked: phones, GPU and NPU delegates, quantized files, trained weights, Windows and macOS.
- Look again if litert-torch supports padding="same" for Conv1d, or if a user needs quantization.

Phase 3 is complete on the CPU. Next: Phase 4. The Pillow exception ends on 2027-01-25.

---

# ONNX export (2026-12-30)

Branch: feat/onnx-0.10.0, started from dev `8705416f`, which has FSDP2, involution and DynOPool.

- zae_engine/deployment.py has one public function, export_onnx. It exports a copy on the CPU in evaluation mode, runs the file with ONNX Runtime for several batch sizes and further inputs of the user, and only then replaces the file at the target.
- The ONNX file is the model artifact: inputs named like the arguments of forward, shapes, and preprocessing or class names as JSON metadata. There is no format of our own.
- New extra: onnx. onnx starts at 1.22, because older versions have published vulnerabilities. With web_log, whose protobuf is below 6, pip chooses onnx 1.22, otherwise a newer one. Nothing imports these packages by default.
- DynOPool computes its output size from a learned value, which has no value during export. export_onnx first runs the model once and stores the sizes, so these layers need a fixed input size.
- Checked on the CPU with PyTorch 2.13 and 2.16, onnxruntime 1.32, and onnx 1.24 and 1.22: differences below 1e-5 for ResNet18, SE- and CBAM-ResNet18, unet_brain, u2net, 1D CNN, EncoderBase with a padding mask, and layers of nn_night. The CI has a step for tests/test_deployment.py, which the wheel suite skips.
- Not checked: ONNX Runtime on GPUs, trained weights of real tasks, a real model above 2 GB (the second file was tested with a lower limit), BERT from Hugging Face.

Next: evaluate the TFLite route, or Phase 4. The Pillow exception ends on 2027-01-25.

---

# DynOPool (2026-12-30)

Branch: feat/dynopool-0.10.0, on top of feat/involution-0.10.0.

- DynOPool1d is the new name of DynOPool. The former name is a subclass that gives a FutureWarning, and will be removed in 1.0.0. TODO.md lists the removal.
- DynOPool1d (signals) and DynOPool2d (images) follow arXiv 2205.15254v2: equations 1 to 6, the lower limit of 1.5 before rounding, and max as aggregation. As in figure 3, only the distance of the query points from the cell centers has a gradient.
- positions() gives the GMACs loss of equation 7 if it is multiplied by the operations per position. The gradient reaches the pooling layer directly before, not earlier ones, because input sizes are plain numbers. The paper does not say which is meant.
- The former DynOPool returned one value per channel and learned nothing. DynOPool() still works, returns another length, and reads old files with a warning.
- Tests write the equations out in loops and compare output, gradient of alpha (finite differences) and complexity. No code of the authors was found, and no result of the paper was reproduced.
- The environment now allows arxiv.org, openaccess.thecvf.com and s-space.snu.ac.kr, approved by the maintainer.
- Backward pass: with the default ratio 0.5 all query points lie exactly on pixels, where the slope changes. With grid_sample, rounding chose the slope, and float32 and float64 gave gradients of 41 and 104 for the same input. Positions are now fractions of integers, so every device uses the slope towards the next pixel.
- tests/nn_night/layers/test_layers_on_cuda.py compares all gradients of DynOPool1d, DynOPool2d, Inv1d and Inv2d with the CPU, and trains them with fp32 and fp16.
- Checked on two Tesla T4 (2026-12-30): Kaggle run 52654003530 of commit `efbb8cdc`, 266 passed, 19 skipped because these GPUs have no native bf16. The run before it, 52652206736, failed only because the new test read the gradient of a tensor that was not a leaf.
- The Kaggle workflow now runs the CUDA tests of tests/trainer, tests/models/builds and tests/nn_night. Before, five others were never run on a GPU, including those of scaled dot product attention.

Next: Phase 3, model artifact and ONNX export.

---

# Involution (2026-12-30)

Branch: feat/involution-0.10.0, started from dev `99388961`. Merged to dev together with feat/fsdp2-0.10.0.

- New layer Inv2d for images. It follows the paper: average pooling for strides, and BatchNorm before the ReLU.
- Inv1d has the options pool="avg" and norm_first=True for the same computation. Its defaults, results and weight names did not change, compared with the former code.
- Tests compare both layers with the formula of the paper, written out position by position. The structure was read from the code of the authors (d-li14/involution), but that code was not run.
- Checked with PyTorch 2.13 and 2.16 on the CPU, and on CUDA by the Kaggle run of the section above.
- DynOPool is still open. The paper (arXiv 2205.15254) could not be opened here, because the network does not allow the host, and no code of the authors was found. Do not implement its sampling positions and gradients from memory.

Next: DynOPool once the paper can be read, or Phase 3, model artifact and ONNX export.

---

# FSDP2 (2026-12-29)

Branch: feat/fsdp2-0.10.0, started from dev `99388961`, which has the merged dependency and attention work.

- Decision: FSDP2 is an option of MultiGPUAddon, strategy="fsdp", and not another add-on. Starting processes, dividing data, stopping, logs and files are the same.
- zae_engine/trainer/_sharding.py makes a working copy whose parameters are divided. The original model stays whole on the CPU. Trainer._whole_state makes the original and the optimizer complete before files or the best weights are written, so files equal those of DDP.
- In evaluation, ranks without a batch repeat one and discard the result, because every forward pass needs all ranks.
- Checked with two CPU processes: ResNet18, unet_brain and an encoder-decoder with a shared weight gave the same weights as DDP after three updates. Also training against one process, resuming in both directions, shared and frozen parameters, three optimizers, bf16, torchrun, PyTorch 2.16.
- Checked on two Tesla T4 with NCCL (2026-12-30): Kaggle run 52644889585 of commit `73d01a78`, 233 passed, 19 skipped because these GPUs have no native bf16. It includes both cases of tests/trainer/addons/test_fsdp.py::test_cuda.
- Not checked: native bf16 on GPUs, and memory use and speed on GPUs.
- Limits: NCCL only for CUDA, no compilation, only forward of the model may be called, whole state in CPU memory of every process.
- Fixed as well: the DDP check of zae doctor --distributed sometimes reported a failure (about 1 of 60 runs, and once in the CI of dev), because a thread of Gloo aborted the process while Python ended. The check now leaves without that phase. 168 repetitions passed.

Next: Phase 3, model artifact and ONNX export.

---

# Scaled dot product attention (2026-12-29)

Branch: feat/sdpa-0.10.0, on top of fix/security-dependencies-0.10.0. Code: zae_engine/models/builds/transformer.py.

- The layers of PyTorch already used scaled_dot_product_attention in training. In inference they use a path of their own, which is slower with a mask and gives NaN for samples of padding only. EncoderBase and DecoderBase now avoid it if there is a mask. Without a mask nothing changed.
- New options that hide later positions: is_causal, tgt_is_causal, src_is_causal. Without other masks PyTorch gets no mask tensor, which flash attention requires.
- Inference on 4 CPU threads, one layer, width 256, length 512, batch 4: 53 to 23 ms with a mask. Two layers of BERT size: 369 to 300 ms at length 512, within -15 to +6 % at lengths 16 to 128. Very short inputs of small models are slower, 0.3 to 0.5 ms per layer at length 8.
- Tests: tests/models/builds/test_scaled_dot_product.py. Its CUDA test runs only with a GPU, so speed and flash attention on CUDA are not checked.
- Checked: wheel suite 1226 passed, 85 skipped, 1 deselected with the former pins, CI with both sets of pins, documentation build and browser checks, all examples with numpy 2 and pandas 3.
- Release 0.9.0: the Kaggle run 52541107560 finished on two Tesla T4, 227 passed, 19 skipped (native BF16 and others). It does not include this branch.

Next: evaluate FSDP2.

---

# Dependencies (2026-12-29)

Branch: fix/security-dependencies-0.10.0, started from dev `435aeef1`. It covers the open Dependabot pull requests 186 to 193, which close by themselves once dev has the changes, or can be closed.

- Allowed ranges: numpy <3, pandas <4, rich <16, seaborn <0.14, wandb <0.33. The lower ends did not change. CPU pins: numpy 2.4.6, pandas 3.1.2, rich 15.0.0. numpy 2.6 needs Python 3.12.
- Actions: checkout, setup-python and upload-artifact v7, download-artifact v8. Publishing with them is only tested by the next push to dev.
- CI has one more job with numpy 1.26.4, pandas 2.3.3 and rich 13.9.4.
- Checked locally with Python 3.11 (numpy 2.4.6, PyTorch 2.13) and 3.12 (numpy 2.6.0, PyTorch 2.16): all tests but four of BERT, which need huggingface.co. The two-process tests ran with 3.12 only. ParquetDataset returns the same values and types with pandas 2 and 3. W&B 0.32 was tested offline.
- Pillow has no fixed release. The exception still ends on 2027-01-25, and the maintainer decides about an extension.

Next: scaled dot product attention.

---

# torch.compile (2026-12-29)

Branch: feat/torch-compile-0.10.0, started from fix/release-0.9.0-record (dev `7f99f889` plus the release record). The version is 0.10.0 now, as the version rules ask after a release.

- Files of save_model and StateManagerAddon have the names of the model without torch.compile. Loading accepts files with and without `_orig_mod.`, also of version 0.9.0, for compiled and original models. This includes models of which only some layers are compiled.
- Changed behavior: a file of a compiled model no longer loads directly into the compiled model without Trainer. The upgrade page says so. weight_buffer keeps the names of the live model.
- MultiGPUAddon warns if the model was compiled in place, because pickling drops that in PyTorch 2.13 and 2.16.
- Not checked: CUDA, and the default backend on Windows, which needs a C++ compiler.
- Checks at `d26d1445`: installed wheel 1194 passed, 83 skipped, 1 deselected, 87% coverage. PyTorch 2.16: the 16 single-process tests passed. CI passed.
- Merged to dev on 2026-12-29.

Next: scaled dot product attention.

---

# Release 0.9.0 (2026-12-29)

Released from `7f99f889`, a fast-forward of main to dev: PyPI, tag v0.9.0 and the stable documentation. The user approved that the push bypassed the rule of main that asks for a reviewed pull request.

- All gates of the release passed. A new environment with zae-engine 0.9.0 from PyPI (Python 3.11, PyTorch 2.16.0) ran four examples of the documentation on CPU.
- The two-GPU check on Kaggle (run 52541107560) had not finished when this was written.

Next: torch.compile checkpoints (TODO.md, PyTorch 2 features), then the open Dependabot pull requests. Decide on the Pillow exception before 2027-01-25.

---

# Documentation entry pages (2026-12-29)

Branch: feat/docs-home-0.9.0, started from dev `4b1d88d9`, whose CI and publication passed, with the menu on the public site.

- The home page has a banner, an example that CI runs (`docs/examples/home.py`), and illustrated tutorials. The entry pages of getting started, guide, tutorials and API use cards with descriptions. The start page opens the language of the browser.
- New documentation dependency: sphinx-design 0.8.0, only in docs/requirements.txt. The Korean pages translate the texts of the theme.
- The illustrations are SVG files in docs/source/images and docs/source/_static. They show no measured results. At the request of the maintainer, pages, pictures and code use gray and one blue only.
- Checks: strict build, publication tests and browser checks in light, dark and small screens. The package did not change.

Merged to dev on 2026-12-29. The user asked to release 0.9.0 from this state.

Next: after the release, PyTorch 2 features in TODO.md, starting with torch.compile checkpoints.

Open: DynOPool does not work as in the paper, groups of residual blocks are not those of ResNeXt, bf16 on two GPUs is not tested, 8 Dependabot pull requests are open (numpy 2 and pandas 3 are major versions), and issues #181 and #100 look complete. Phase 3 (ONNX) has not started.

---

# Documentation per version (2026-12-29)

Branch: feat/versioned-docs-0.9.0, started from fix/review-followup-0.9.0 at `641e0223`. Both are merged to dev on 2026-12-29. CI of `632abd58` passed.

- The version in pyproject.toml is 0.9.0 now, because the documentation of dev described 0.9.0 but showed 0.8.0. Nothing is released by this: only a push to main does that.
- Every published page has a menu with one entry per version, now 0.9.0 (dev), 0.8.0 (stable) and 0.7.6. It keeps the page if the other version has it. The pages of 0.8.0 and 0.7.6 get one script tag. `publish_docs.py --check-dev-changes` makes sure that a dev publication changes nothing else in them.
- The [rules for versions](../README.md#versions) apply to all authored pages, and `build_docs.py` checks them. The migration page is called Upgrading and starts with the newest version. Install commands name the version of the page.
- Checks: 8 publication tests, both channels built, browser checks in three widths. The publication of 0.9.0 to dev and then to stable was rehearsed on a copy of the docs branch with the real archives.
- The workflow checked the public dev site after the merge.

Next: see above.

---

# Follow-up of the review fixes for 0.9.0 (2026-12-29)

Branch: fix/review-followup-0.9.0, started from dev `2de952c6`. Merged to dev on 2026-12-29. CI of `641e0223` passed. Two independent reviewers read the fixes below and found defects that they had introduced or left. All are fixed.

- Rule for this branch, set by the user: nothing that ran in 0.8.0 may raise an error now. Negative labels and unknown arguments of SE1d and CBAM1d therefore give warnings instead of the errors that the fixes below introduced.
- Regressions of the fixes below: full backward hooks in DimConverter, NaN, columns and empty signals in SignalScaler and SignalFilter, complex, uint16 and reversed inputs, integers and doubles in RotaryPositionalEncoding, memory of BijectiveMetrix, false warnings about batch_first. np2torch and torch2np only convert keyword arguments with `keywords=True`, so that functions of users do not change.
- Left before: the pause at exit now also covers a process group that the user created. Buffers that were added to a converted layer are kept.
- Found while comparing: SinusoidalPositionalEncoding truncated its values for integer input, and `loss.mse` could overflow in half precision. Both were new since 0.8.0.
- Comparison with 0.8.0 (`c91295e6`): 8455 inputs of metrics, losses, data, blocks, layers and DimConverter gave no new error. The tests of 0.8.0 without BERT give 907 passed and 4 failed with the new code. The four expect corrected results: scaling across the batch, and top-k accuracy that counts every score as correct.
- Found by CI at `1f0f49a4`: Ctrl+C ended a loader worker that was still importing, and PyTorch then raised an error in the main process. This race also exists in dev. SignalHandlerAddon now blocks SIGINT while workers start, which they inherit. On Windows, the gap remains. With a delayed worker, the tests failed in 4 of 4 rounds before and passed in 6 of 6 after, on PyTorch 2.13 and 2.16.
- Checks: wheel suite 1176 passed, 83 skipped, 1 deselected, 87% coverage. PyTorch 2.16: 642 passed, 1 skipped, without BERT and the trainer. The documentation builds.
- Not shown: a benefit of the pause for a process group of the user. A reviewer saw 4 aborts in 90 runs before. Here, neither dev (92 runs) nor this branch (80 runs) aborted.
- Not covered: GPU, and inputs outside of this comparison.

Next: see above.

---

# Fixes of the independent review for 0.9.0 (2026-12-28)

Branch: fix/independent-review-0.9.0, started from dev `0b8ed88e`. Merged to dev on 2026-12-28. CI and checks of `2057bc14` passed: installed wheel 1147 passed, 83 skipped, 1 deselected, 87% coverage. PyTorch 2.16: 654 model, metric and data tests and 321 add-on tests passed. Docs build passed. Three independent reviewers read all changes since 0.8.0 and related older code. All 12 main findings and the less urgent ones are fixed or documented. The [migration guide](../source/en/guide/migration.md) lists the changes for users.

- Trainer: the Ctrl+C fix did not cover MultiGPUAddon, because it creates its own iterator. Both use `_start_iterator` now. The test that stops a run while a worker holds the lock covers this combination, and times out without the fix.
- DimConverter: LazyLinear, LPPool with a tuple, hooks bound to the old layer, and additional buffers. The documentation of the policies names both exceptions.
- Models: attention that ends with an activation, rotary positions in half precision, `get_output_shape` without a classifier, `batch_first` in partial factories, zero_initializer with UNetBlock. Models that 0.8.0 pickled as a whole run again.
- Metrics, losses and data: see the migration guide. The test of SignalScaler for 2-D input expected the defect, scaling across the batch, and has other expected values now.
- Compatibility kept: SignalFilter still returns (1, length) for a signal of shape (length,). `RunLengthCodec(merge_closed=True)` still merges different classes, because its tests define this. BijectiveMetrix merges on its own instead.
- Layer factories with **kwargs get a warning if their layers are not batch first. Passing batch_first to them could break factories that already set it.
- Only documented: BatchNorm1d after Linear in DimConverter, u2net in 1d, and initial weights of CBAM.
- Found by the checks: started with torchrun on CPUs, a process sometimes aborted (SIGABRT) after a complete run. A Gloo thread released the tensors of its last operation while Python ended, as a core dump shows. The dev code did so too. In total 9 of 200 repetitions failed without the fix, a pause of 0.1 seconds after the process group is closed, and 0 of 120 with it.
- The new tests were also run against the code before the fixes, where 53 of them failed.
- No GPU run. Published sources of U2-Net and CBAM were not compared.

Next: see above.

---

# Hang after Ctrl+C (2026-12-28)

Branch: fix/ctrl-c-worker-hang, started from dev `f4089ea4`. Merged to dev on 2026-12-28. Checks of `1b3ae12d`: installed wheel 1087 passed, 83 skipped, 1 deselected, 87% coverage. Signal tests on PyTorch 2.16 and CI passed.

- Symptom: `test_real_signal_with_loader_workers[spawn-SIGINT]` ended after 120 seconds in CI for `48b65cbc` and `f4089ea4`. 0.8.0 is affected.
- Cause: Ctrl+C also reaches the loader workers. One that gets a KeyboardInterrupt right after it acquired the lock of the shared Event of the DataLoader never releases it. The main process then waits in `_shutdown_workers`. Forked workers ignored the signal already.
- Fix: while SignalHandlerAddon handles SIGINT, workers of a torch DataLoader ignore it as soon as they are ready. One that is still starting may end with a traceback, but holds no lock. The worker_init_fn of the user still runs.
- A test sends the signal at this moment. Before the fix it hangs with spawn and forkserver.
- Not covered: runs without SignalHandlerAddon, persistent workers that exist before the run, and SIGTERM or SIGKILL sent to the workers themselves.

---

# CBAM (2026-12-28)

Branch: feat/p2-05-cbam-options, started from dev `6c201977`. Merged to dev on 2026-12-28. Checks of `d09abe9d`: installed wheel 1084 passed, 83 skipped, 1 deselected, 87% coverage. PyTorch 2.16: 202 related tests passed. Docs build and CI passed.

- Fix: CBAM1d multiplied its input twice, so that it calculated x * x * attention and removed the sign. 0.8.0 did so too. Weights still load, but outputs of CBAM models change.
- New options `max_pool` and `spatial_norm` in CBAM1d, `cbam_injection` and the CBAM-ResNets, and `max_pool` in SE1d. They are off by default and add no keys then.
- The tests compare with the formulas of the paper and authors, written with torch functions. No GPU run.

---

# Options that follow papers (2026-12-28)

Branch: feat/p2-05-model-options, started from dev `a817804a`. Merged to dev on 2026-12-28. Checks of `29de065f`: installed wheel 1076 passed, 83 skipped, 1 deselected, 87% coverage. Model tests on PyTorch 2.16: 324 passed. Docs build and CI passed.

- AutoEncoder and VAE: `act_layer` selects the last activation. DDPM uses it.
- SE and CBAM: `reduction` and `placement` in both injections and all ten factories. BasicBlock and Bottleneck have a slot `attention`, which is None and adds no keys to checkpoints.
- u2net: channels and computation of the paper, 44,009,869 parameters. RSUBlock and NestedUNet have the option `original`, and NestedUNet takes channels per layer.
- Defaults are unchanged. The code of default paths was kept, and tests check keys and sizes. Outputs before and after were not compared numerically, and neither was the published source of U2-Net. The reference in the tests was written from it.
- SE-ResNet matches torchvision with SqueezeExcitation. CBAM: see above.
- No GPU run.

Next: DynOPool if wanted, then an independent review before 0.9.0.

---

# Metrics, losses, data and DDPM (2026-12-28)

Branch: fix/metrics-loss-data, started from dev `62364ffd`. Merged to dev on 2026-12-28. Follows a review of the modules that no phase had covered. The [migration guide](../source/en/guide/migration.md) lists all changes for users.

- Metrics: interval IoU and GIoU, classes of miou, top-k of Acc, tensors and inclusive ends in BijectiveMetrix.
- Losses: mse and GIoU have gradients. soft_miou is new, because mIoU scores labels and cannot train.
- Data: batch axis of y in CollateBase, labels per chunk in UnifiedChunker. Assertions of its tests that were commented out are active now.
- Trainer: the loss history kept every output of every step in memory.
- DDPM: the example could not train at all, because the collator returned lists. Sampling always used the first prediction. The sigmoid, DDIM, the cosine schedule and get_sigma were wrong as well. Tests use synthetic images. MNIST and image quality were not checked.
- CNNBase.get_output_shape no longer changes normalization statistics and works on CUDA models.
- Three tests of Acc expected the defect. They now ask for k=3, with the same expected value.

Next: options for SE and CBAM placement, U2-Net and the last activation of AutoEncoder, and DynOPool. Then an independent review before 0.9.0.

---

# P2-04 Model contracts and pretrained models (2026-12-28)

Branch: feat/p2-04-model-contracts, started from dev `47346826`. Merged to dev on 2026-12-28. All blocks, layers, builders and foundations were read. ResNet, U-Net and BERT were compared with reference implementations by running both. Differences from papers were written from knowledge of the papers, without opening them, and need a review. The result is the page guide/architectures.

- Pretrained models: ResNets equal torchvision (since 0.8.0). unet_brain kept random biases and now equals the original, also with the real published weights (sha256 e012d006...). bert_base had 8 heads, ReLU, another epsilon, a random pooler and attention over the batch. It now equals BertModel of transformers 5.27.1 with random weights. The real BERT weights cannot be downloaded here.
- EncoderBase and DecoderBase documented batch first but created layers that are not. The default is now batch_first=True. This changes outputs, not weight shapes.
- Also fixed: the default encoder of TransformerBase raised TypeError, src_mask was used as memory_mask, position encodings and BertBase failed on CUDA, ConvBlock ignored kernel_size and failed with pre_norm and other channels, CBAM1d changed its input.
- Only documented, because a fix changes published architectures or needs a design: NestedUNet, SE-ResNet and CBAM-ResNet, DynOPool (does not work at all), GumbelSoftMax, relative and rotary encodings, groups in residual blocks.
- The BERT comparison needs transformers, which hosted CI does not install. It is skipped there and ran here.
- Checks of `e227d28b`: installed wheel 1012 passed, 83 skipped, 1 deselected, 84% coverage. PyTorch 2.16: 193 passed, 3 skipped. Docs build passed.
- CUDA was not run. The meta device stands in for it, and two tests for real CUDA are skipped without a GPU.

Next: ask the user which of the documented differences to fix, then an independent review before 0.9.0.

---

# Resource limits, precision fallback and DimConverter (2026-12-28)

Branches: feat/release-robustness, started from fix/release-0.8.0-review (dev `fb6da141` plus the release record), and feat/p2-03-dim-converter on top of it. Merged to dev on 2026-12-28 without independent review. Requested by the user after release 0.8.0. The version is still 0.8.0 and the documentation says 0.9.0 for the changes of DimConverter.

- The Kaggle workflow ends with a warning instead of a failure if Kaggle assigns no GPU within 5 hours or refuses the run because of the quota or open sessions. The words of a refusal are matched as "quota" and "session count", which has not been seen in a real answer. Failed tests and an unreachable Kaggle still fail. Releases never waited for this workflow.
- The check of the public documentation waits up to 45 minutes for GitHub Pages instead of 2. Wrong content still fails after 12 attempts.
- PrecisionMixerAddon logs a warning if "auto" or a list falls back, for example from bf16 to fp16.
- DimConverter has weight policies (None, "sum", "inflate", "center", function), axis, strict and a report of unsupported layers. None stays the default.
- Fixed in DimConverter: bias=False was ignored; 1d -> 3d and 3d -> 1d only took one step; layers of other dimensions changed too; the second use of a shared layer was not replaced; rectangular kernels lost a size; device, type, mode, frozen state and hooks were lost; a second convert mixed results; subclasses of layers raised KeyError.
- SE-ResNet and CBAM-ResNet had biases only because of the first of these. They now ask for them, so their checkpoints still load. Converted models with convolutions without bias, such as CNNBase, have fewer parameters than before. The models guide says how to load their old checkpoints.
- With "sum", a ResNet-18 with circular padding gives the same output as the 2D model on inputs that are constant along the removed axis. Transposed convolutions with a stride only match on average.

Checked on `28a2095d`: 978 passed and 81 skipped with the installed wheel (Python 3.11, PyTorch 2.13), model tests on PyTorch 2.13 and 2.16 (185 passed each, without BERT, whose files cannot be downloaded here), documentation build, hosted CI on both branches. Not checked: a refusal by the real Kaggle, and the precision warning on a real GPU without bf16.

---

# Release 0.8.0 preparation (2026-12-27)

Branch: fix/release-0.8.0-review, started from dev `f9fc1d16`. Merged to dev on 2026-12-27. The user asked for these steps and then 0.8.0: merge both branches to dev, run the CUDA tests on two GPUs of Kaggle once, review the security changes independently, and end Phase 1.

- Two reviewers who had not written the code examined security (docs/design/security.md) and the changes since `ae6ef909`. Each found one problem that blocked the release: pretrained ResNets, and U-Nets with subclasses of UNetBlock. Both are fixed.
- Pretrained ResNets also kept random biases, because the convolutions of torchvision have none. They are now zero, and outputs equal those of torchvision.
- encoder.fc of AutoEncoder stays frozen. The migration guide says how to use the encoder as a classifier.
- A run that fails in its first batch still counts as an unfinished epoch, although no weight changed. This is on the safe side.
- Final check of the installed wheel on Python 3.11 with PyTorch 2.13: 926 passed, 81 skipped. The tests on two GPUs passed, see below.
- The version is 0.8.0. A push to main publishes it to PyPI after the audit and CPU gates.
- Released on 2026-12-27 from main `fb6da141`, a fast-forward of dev: PyPI, tag v0.8.0 and the stable documentation. The push bypassed the rule of main that asks for a pull request. A new environment with zae-engine 0.8.0 from PyPI (Python 3.12, PyTorch 2.16) passed `uv pip check` and zae doctor --distributed on the CPU. The Kaggle workflow on main gave 227 passed, 19 skipped.
- The first check of the public documentation failed, because GitHub needed 20 minutes for the Pages build and the check gives up earlier. Running that job again passed.
- Dependabot still listed 183 open alerts at 23:54 UTC. Its dependency graph was from `0ae46278` and had not read the new files. Check again.
- The temporary branch feat/kaggle-first-run only adds itself to the triggers of the Kaggle workflow. Do not merge it.

---

# P2-02 AutoEncoder without fixed channels (2026-12-27)

Branch: feat/p2-02-autoencoder. Merged to dev as `f9fc1d16` on 2026-12-27, revised on fix/release-0.8.0-review after a review.

- AutoEncoder and VAE worked with exactly four stages and blocks with expansion 1. Skip connections only worked with UNetBlock. Channels now follow from layers and the expansion of the block.
- encode and decode give subclasses the features explicitly. Hooks still collect them, as in 0.7.6. The merged version walked the stages itself, which ignored hooks and changes of the encoder, and gave subclasses of UNetBlock another architecture. UNetBlock is unchanged again.
- The skip feature comes from the layer relu2 for UNetBlock, its subclasses and custom blocks with this layer. For all others it is the input of the stage.
- The hooks, feature_vectors, get_hooks and remove_hooks stay, so subclasses written for 0.7.6 keep working. A separate HookManager is not needed.
- The bottleneck now uses groups and norm_layer. Models saved with other values than the defaults do not load.
- encoder.fc was never part of the result. It stays in the state dict but no longer requires gradients, because DDP waits for the gradients of all parameters that do.

With four stages and default options, state dict keys, initial weights, outputs, updated BatchNorm statistics and all gradients are bit-identical to `ab66391a` for AutoEncoder with UNetBlock (with and without skip connections) and BasicBlock, for conditional VAE, and for unet_brain.

Next: the DimConverter policies, after release 0.8.0.

---

# CUDA tests on two GPUs of Kaggle (2026-12-27)

Branch: feat/kaggle-gpu-check, started from dev `ab66391a`. Merged to dev as `f9fc1d16`.

- scripts/run_kaggle.py sends one commit to a private Kaggle notebook with two T4 GPUs, waits and prints its log. It only succeeds if the log ends the tests of exactly this commit. On Kaggle it installs the repository into a new environment, requires two GPUs, and runs zae doctor --distributed and the CUDA, MultiGPUAddon and integration tests.
- The workflow GPU (Kaggle) runs it after pushes to main only, as the user decided. Runs do not overlap. Without the repository secret KAGGLE_API_TOKEN it only shows a warning that the tests did not run.
- T4 has no native bf16, so those cases are skipped there. They passed on one RTX 3070 before.
- A manual start needs the workflow file on main.

Checked here: the script that runs on Kaggle was executed on a CPU machine, without the choice of the PyTorch build for the driver and with zero instead of two expected GPUs. The Kaggle API was replaced by a stand-in in the tests.

First attempt on 2026-12-27, from feat/kaggle-first-run: Kaggle accepted the token and the notebook, but it stayed QUEUED for 80 minutes until the workflow gave up. No test ran, so NCCL is still not validated. The cause is unknown: a long queue, or the phone verification, quota or open sessions of the account. The script now waits up to 5 hours and says when no GPU was assigned.

Second attempt on 2026-12-27, commit `db196dc7` (run 52155523176): two T4 GPUs, PyTorch 2.16.0+cu132. zae doctor --distributed worked with NCCL, including MultiGPUAddon. The tests gave 224 passed, 19 skipped (no native bf16) and 1 failed. If a rank died without an exception, the error could name the rank that only lost its connection. This was a case with two CPU processes and Gloo.

Third attempt on 2026-12-27, commit `fc6a47be` (run 52169839521): waiting 3 seconds for the rank that ended first was not enough. The same case failed, with 225 passed and 19 skipped. The starting process now looks at the exit codes again after the grace period, and the message contains both failures. test_silent_exit_is_named_even_if_another_rank_reports_first covers it.

Fourth attempt on 2026-12-27, commit `18c3deda` (run 52178738432): release code `a98bf673` plus a measurement in the Kaggle script. 227 passed, 19 skipped, 0 failed. The two-GPU cases train and resume with fp32 and fp16 over NCCL. The bf16 cases need another GPU.

- Cause of the failure: Kaggle showed the exit code of the dead process about 0.06 seconds after the other rank had reported the lost connection. The version that waited 3 seconds read each exit code twice and lost an exit between the two reads. The final version reads it once.
- Not tested: bf16 on two GPUs, more than two GPUs, several machines.

Next: the first push to main starts the workflow again, without the measurement.

---

# P2-01 CNNBase dilation and custom blocks (2026-12-27)

Branch: feat/p2-01-cnnbase, started from dev `a7dd8046`. Merged to dev as `ab66391a` on 2026-12-27.

- CNNBase and AutoEncoder accepted dilation and ignored it. UNetBlock swallowed it, BasicBlock refused it, and Bottleneck failed in the residual sum because its padding did not follow. All blocks now apply it. Strides, output shapes and weight shapes do not change.
- Decision: dilation keeps the strides of the stages. Replacing strides with dilation, as in DeepLab, is not offered.
- Blocks without expansion, functools.partial of a block, normalization without weights, and blocks of different expansion in one make_body call now work. dilation is only passed if it is not 1, so blocks without this parameter keep working and fail clearly otherwise.
- With default options, initial weights and outputs of CNNBase with three blocks and of a U-Net are bit-identical to `a7dd8046`.

Known and unchanged: groups only affects the second convolution of BasicBlock, and the bottleneck of AutoEncoder ignores groups and norm_layer. Both change weight shapes. The second belongs to the AutoEncoder work.

Next: review and merge, then the fixed channels of AutoEncoder.

---

# Fixes after the independent review of Phase 1 (2026-12-27)

Branch: fix/phase-1-review, started from dev `ae6ef909`. Merged to dev as `a7dd8046` on 2026-12-27, where hosted CI passed 25/25.

Two reviewers who had not written the code found 10 major and 14 minor problems. All are fixed or, where stated, documented.

Several processes:
- A DistributedSampler gave every process started by `run` the same samples. Now corrected per rank, and checked under torchrun.
- ReduceLROnPlateau per batch used the loss of each rank, so learning rates diverged. It now uses the mean.
- The generator of a loader did not advance between two calls of `run`.
- A stop requested at the very end was lost or known to one rank only.
- Under torchrun, ranks with different progress, best loss, learning rate or loaded checkpoint now raise ValueError.
- CUDA tensors held by the trainer were loaded on CPU in the processes. They now move to the GPU of the rank.
- Optimizer hooks and attributes, loaders with running persistent workers and buffers that are not contiguous now work.
- save_model, save_state and save_checkpoint write on rank 0 only, also between runs.
- An error is reported before the process group closes, and the starting process reacts to the report.
- Documented: loss histories, consumed_batches and lifecycle add-on states cover rank 0 only.

One process:
- PrecisionMixerAddon bypassed an overridden _optimizer_step with fp16. The new hook Trainer._apply_update replaces it.
- save_checkpoint after a stopped or failed epoch replaced a good file. It now raises CheckpointError until an epoch completes or a checkpoint is loaded.
- A NaN loss became the best loss.
- A second W&B run with an ID chosen by the user did not continue the first.
- A signal during the restoration of handlers left the handler installed.
- apply_weights reads resume.ckpt. Links are written through. zae doctor --distributed ends all processes after a timeout.
- Documented: a repeated epoch may replace a better model file with checkpoint_every above 1. The migration guide lacked changes that alter results, such as SchedulerChain learning rates.

Every new regression test was run against `ae6ef909` and failed there (the torchrun test did not end), except the zae doctor test, the CUDA test and the unit tests of new helpers.

Validation at `b717c9f0`: installed wheel 845 passed, 81 skipped, 82% coverage (Linux, Python 3.11, torch 2.13). Hosted CI 7/7 on Linux and Windows with Python 3.11 and 3.12. Python 3.12 with torch 2.16: test_mpu.py 87 passed, 7 skipped. The documentation builds and the API import check passes.

GPU run by the user on this branch (Windows, RTX 3070): `test_mpu.py -k cuda` 5 passed, 3 skipped for lack of a second GPU. This includes the new test for CUDA tensors held by the trainer. `test_integration.py` and `test_precision_policy.py` 172 passed, none skipped.

Not run: NCCL, two GPUs, several computers, the W&B service.

Next: a run on two GPUs with NCCL before Phase 1 ends. The user does not want to rent a server that needs a payment account.

---

# P1-05 distributed training, with its parts of P1-06 and P1-07 (2026-12-27)

Branch: feat/p1-05-distributed, started from dev `97589a2d`. Merged to dev as `ae6ef909` on 2026-12-27. Reviewed afterwards, see above.

- MultiGPUAddon was rewritten. It starts one process per device, or uses those of torchrun. New module trainer/_distributed.py holds launching, sharding and coordination.
- Training shards are even. Evaluation deals out the original batches without repetition. Rank 0 collects the logs of a pass, computes metric_on_epoch_end and shares the result.
- Before every batch the ranks exchange their status over a separate Gloo group. Stops, missing batches and dead loader workers are therefore handled at the same batch everywhere.
- The first failure is raised in the starting process. Other ranks get 15 seconds to clean up. A rank stuck in communication cannot raise, so after 5 seconds a watcher thread runs on_error and cleanup of its add-ons and ends it. The first Windows CI run showed that rank 0 did not clean up there.
- Checkpoint format 2 adds the random states of ranks 1 and up. Format 1 files still load. Only rank 0 writes files.
- SignalHandlerAddon works with MultiGPUAddon. The starting process forwards a stop to its workers.
- Workers leave with os._exit after running exit functions. With a normal interpreter shutdown, a worker sometimes aborted with SIGABRT after its work was done. The abort was seen repeatedly in one test before the change and not after it. Its origin inside torch was not traced.
- torchrun keeps its process group until exit, because starting a second one on its store failed.

Validation (Linux, Python 3.11, torch 2.13, two CPU processes with Gloo): updates equal one process with the doubled batch within 2e-6. Interrupted and resumed runs with shuffling, dropout, bf16, W&B stand-in and scheduler equal uninterrupted runs exactly. Also tested: torchrun, SIGINT, SIGTERM, a killed starting process, a failing and a vanishing rank, a failed write, empty batches. Removing the buffer sync, the per-rank random states or the log order each made a test fail.

scripts/run_cpu.py now has a main guard. Without it every worker started the whole suite again and memory ran out. At `d7c9d151`: installed wheel 807 passed, 80 skipped, 82.28%, and hosted CI 7/7 on Linux and Windows with Python 3.11 and 3.12. Python 3.12 with torch 2.16 passed test_mpu.py (74 passed, 6 skipped) at an earlier state of the branch.

On Ubuntu CI, one SIGINT run failed with FileNotFoundError from the socket of a loader worker. Such errors after a stop now end the run normally, also with one process. The exact order of events was not reproduced locally.

Code in worker processes does not count towards the coverage figure.

torchrun is tested on Linux only. PyTorch 2.13 cannot start it on Windows (no libuv, USE_LIBUV=0 is ignored), so Windows tests start the processes with the same environment variables.

First GPU run (Windows, RTX 3070, torch 2.13.0+cu130, two processes on one GPU): all three shared cases crashed with 0xC0000005 in the first backward. A script without zae-engine showed that all_reduce of CUDA tensors with Gloo crashes there, while broadcast and averaging in CPU memory work. Windows with CUDA now uses a DDP communication hook that averages in CPU memory. At `a94ceec6` the user repeated them on the same computer: fp32, fp16 and bf16 passed with resume (3 passed, 3 skipped for lack of a second GPU), and zae doctor --distributed reported the two PyTorch failures and a working MultiGPUAddon. New command: zae doctor --distributed runs such checks for users and names the culprit.

Not run: NCCL, two GPUs, several machines. test_cuda_training_and_resume has a "shared" variant that puts two processes on one GPU with Gloo, and a "separate" one that needs two GPUs. Known: zae_cli/example_mpu_script.py passes options that no version accepts, and was not changed.

---

# P1-08 single-process integration (2026-12-26)

Branch: feat/p1-08-integration, started from dev `86a6ba8d`. Merged to dev on 2026-12-27 without independent review. One library bug was found and fixed, see below.

- tests/trainer/test_integration.py runs all 16 combinations of the precision, checkpoint, signal and W&B add-ons, every order of the four, and interrupted then resumed runs after a stop and after an error. Results must equal the reference exactly. CPU fp32 and bf16 run everywhere. CUDA fp32, bf16 and fp16 cases are skipped without a GPU.
- tests/trainer/addons/test_signal_handler.py now also sends a real Ctrl+C console event on Windows, to the trainer and its loader workers.
- New bilingual page guide/migration.md, a table of tested versions in getting-started/install.md, and docs/examples/resumable_training.py.

Comparison with the published 0.7.6 wheel (torch 2.13, CPU): eight training setups gave identical weights, best models, learning rates and metrics. Old state files load with allow_legacy_pickle=True. The only removed public import is NeptuneLoggerAddon. Test mode no longer processes valid_loader.

Validation: four faults put into the code on purpose (random state, optimizer state, W&B exit code, signal handlers) all made the integration tests fail. Installed wheel on Python 3.12 with torch 2.16.0: 724 passed, 75 skipped, 85.37% coverage. See the CI of this branch for torch 2.13 on Linux and Windows.

The first CI run failed once in the Bottleneck forward test, which could draw a 1x1 input that BatchNorm rejects in training mode. The BasicBlock test wrongly expected errors for sizes 2 to 5, and the Inv1d test could draw an input that leaves one value. All three now use valid sizes, and the residual blocks check the 1x1 error explicitly. All other tests with random sizes were repeated with values near their limits.

The first run on the user's RTX 3070 (commit 6154bb9d) failed in the CUDA cases, because Trainer passed torch.device("cuda") to torch.cuda.set_device, which needs an index. Release 0.7.6 has the same bug. The earlier GPU tests always used an index. Trainer now keeps the current device in that case, and accepts device="cuda" as documented in the README. After the fix (92557fcb), the user repeated `python -m pytest tests/trainer/test_integration.py -q -rs --tb=line` on the same computer (Windows, Python 3.12.10, torch 2.13.0+cu130): 143 passed, none skipped. This covers CUDA fp32, bf16 and fp16 in all combinations.

Open for the Phase 1 exit: P1-05 with its per-rank parts of P1-06 and P1-07, all DDP combinations, and independent reviews. Phase 1 is not complete.

---

# P1-07 signal handling and W&B logger (2026-12-26)

Branch: feat/p1-07-signal-logger, started from dev `1b85f95e9e3a4a92c04f576620ab2c26122edbb9`. Merged to dev on 2026-12-26 without independent review.

- SignalHandlerAddon (new): the first SIGINT or SIGTERM only calls request_stop. A second one restores the original handler and raises the signal again. Handlers are restored in cleanup. Ignored signals and handlers installed by others during the run are left alone. Outside the main thread it warns and does nothing. Distributed runs are rejected until P1-05.
- Trainer: new property stop_reason. After a stop, a loader with workers is not asked for another batch, and dead workers count as part of the stop, because a terminal sends Ctrl+C to workers too.
- WandBLoggerAddon is now a LifecycleAddon and a normal import. wandb itself is imported only when configured. The run closes on every outcome and is marked failed after errors. Its ID is part of resumable checkpoints. Only rank 0 logs.
- Checkpoints: add-ons without state no longer have to match when loading, so SignalHandlerAddon can be added or removed later.

Behavior changes: the W&B run opens in Trainer.run, not in the constructor, so trainer.web_logger does not exist before. Epoch results are logged as epoch/..., and unknown web_logger keys are rejected.

Validation (Linux, Python 3.11, torch 2.13 CPU): installed wheel with `python -I scripts/run_cpu.py`, 645 passed, 11 skipped (10 GPU, 1 without wandb), 85.62% coverage. test_web_logger.py is now part of the CPU run with a stand-in client. With wandb 0.17.9 offline, all 11 tests passed. Strict bilingual docs build and verify_api_imports.py passed. Real signals were sent to process groups with fork and spawn workers.

Not run: the W&B service, real Ctrl+C in a Windows console, GPU runs of this change, and several processes with DDP.

Next: P1-08 for the single-process scope, or P1-05 when several GPUs are available.

---

# Single-GPU validation of P1-04 and P1-06 (2026-12-26)

Run by the user on their own computer at dev `1b85f95e9e3a4a92c04f576620ab2c26122edbb9`. The output was pasted into the session.

- Environment: Windows, Python 3.12.10, torch 2.13.0+cu130, NVIDIA GeForce RTX 3070, source tree installed with `pip install -e .`.
- Command: `python -m pytest tests/trainer/addons/test_precision_policy.py tests/trainer/addons/test_mix_precision.py tests/trainer/addons/test_checkpoint.py -v -rs`
- Result: 69 passed, none skipped. This covers real fp16 with GradScaler, native bf16, auto selection, and saving and restoring a checkpoint with CUDA random states.
- Not covered: several GPUs, and speed or memory use of real models. The tests use very small models.

Next: P1-07 for a single process, on this branch (feat/p1-07-signal-logger). Coordinated stops across ranks wait for P1-05.

---

# Best weights kept in memory (2026-12-26)

Branch fix/best-weight-buffer from dev `e645faeffcffbcdec1138b78f387052af2f34c9a`, which contains P1-04 and P1-06.

- Fixed: `Trainer.weight_buffer["weight"]` held references to live parameters. `apply_weights()` without a file therefore did not restore the best epoch.
- It now holds one CPU copy of the best weights. Before, it grew by one entry per improvement, all pointing to the same parameters. `weight_buffer["epoch"]` still lists every improvement.
- load_checkpoint clears the buffer, because those weights do not belong to the restored best loss.
- Verification: installed wheel 619 passed, 10 skipped. Total coverage: 84.34%. Strict bilingual docs build passed.
- The dev run of e645fae failed once on Windows 3.12 in the CBAM1d forward test. The test expected an error for random inputs shorter than the kernel, but the padding makes them valid. The expectation was corrected and now covers short inputs every time. The library did not change.
- CUDA tests are still open. No computer with a GPU was available to the session.

Next: run the CUDA tests of P1-04 and P1-06 on one GPU. Then P1-07 for a single process.

---

# P1-06 — Checkpoint and resume, single process (2026-12-26, review pending)

Branch feat/p1-06-checkpoint on top of feat/p1-04-precision. [Design](../design/phase-1.md). The design makes P1-06 depend on P1-05. The user deferred P1-05, so per-rank random states, rank-zero writes and coordinated errors are left out, and distributed runs with checkpoint_every fail before training.

## Changes

- StateManagerAddon: `checkpoint_every` (default 0), `save_checkpoint` and `load_checkpoint`. Schema version 1 is in `zae_engine/trainer/_checkpoint.py`. Loading is weights-only with no fallback.
- Automatic checkpoints are written after every on_epoch_commit hook, so add-on state belongs to the saved epoch.
- Loading checks schema, optimizer and scheduler types, scheduler mode, precision, model shapes and add-ons first. A failure during restore puts the previous state back.
- All files are replaced atomically, including the best model export. A killed process may leave a .tmp file.
- `ProgressChecker.state_dict` and `load_state_dict`.
- Compatibility: an unknown save_format raises ValueError. Before, the model was silently not saved. load_state and its files are unchanged.

## Verification

- Installed wheel: 618 passed, 10 GPU skips, 1 deselection, coverage 84.30%. API imports and strict bilingual docs build passed.
- Resumed and uninterrupted training end in identical states, including random states, for six scheduler setups, bf16 and fp16 (CPU, device check replaced).
- Removing one restore step at a time made the resume tests fail for random states, optimizer, scheduler, scaler and add-ons. Best loss was not detected and got its own test.
- A process killed with SIGKILL while writing the third checkpoint resumed at epoch 2 and ended identical to an uninterrupted run.
- Not run: CUDA, including test_cuda_resume.

## Open

- Existing bug, not changed here: `Trainer.weight_buffer` stores references, so the in-memory best weights follow later training and `apply_weights()` without a file does not restore the best epoch. The files are correct.

Next: review and merge P1-04 and P1-06. P1-07 can then start for a single process. P1-05 remains open.

---

# P1-04 — Precision policy (2026-12-26, review pending)

Branch feat/p1-04-precision from dev `6692e59742d6e6afdc92a73a3dd021e412eee66d`. The user asked for P1-04 and then P1-06, and deferred P1-05 because final validation needs several GPUs.

- PrecisionMixerAddon now uses the Trainer hooks instead of replacing run_batch. Clipping, optimizer_updates and scheduler rules therefore apply to it too.
- Fixed: bf16 ran float16 autocast, and with "auto" also a scaler. gradient_clip was ignored. A batch scheduler advanced after a skipped overflow update. CUDA was synchronized after every batch.
- Unsupported modes raise ValueError. Before, unknown names were accepted silently.
- Compatibility: precision="auto" on CPU selects fp32 instead of raising. `trainer.precision` is still a list in priority order, now without unsupported entries. `active_precision` is new. Reduced precision outputs are logged as float32.
- Verification: installed wheel 581 passed, 9 GPU skips, 1 deselection, coverage 83.53%. Strict bilingual docs build passed. fp16 logic ran with a real GradScaler and float16 autocast on CPU, with only the device check replaced.
- Not run: any CUDA test, including the two new ones in test_precision_policy.py. No performance claim.

Next: P1-06 on top of this branch, limited to a single process.

---

# Neptune removal (2026-12-26)

Branch feat/remove-neptune from dev `c7a72076ae4fe02979ea8d082b2d518c64ceef6c`, which contains P1-03. The user requested the removal. Neptune's [transition hub](https://docs.neptune.ai/transition_hub) gives March 5, 2026 as the shutdown date.

- Removed NeptuneLoggerAddon, the neptune dependency in the web_log extra, its tests and the audit pin. WandBLoggerAddon and its web_logger argument are unchanged.
- Breaking: importing NeptuneLoggerAddon now fails. Mention it in the notes of the next release. Release 0.7.6 still contains it.
- This resolves the shared web_logger item in the P1-03 section below.
- Checks: installed-wheel CPU suite 558 passed, 7 GPU skips, coverage 82.52%. The four W&B tests passed with wandb 0.17.9 in disabled mode, not against the service. Strict bilingual docs build and API import check passed. The web_log audit runs only after a push to dev.

Next: P1-04 precision policy or P1-05 execution strategy.

---

# P1-03 — AddOnMerger and P1-02 review fixes (2026-12-26, review pending)

Branch feat/p1-03-addon-merger from dev `d1583c222c4ef87b9b0df85c978396f1578c73ed`, which contains P1-02. [Design](../design/phase-1.md). Main, PyPI and the security exit remain on hold.

## P1-02 review

The user asked for a check of the merged P1-02 code. It was done by the author, not an independent reviewer. Four defects were reproduced and fixed in a separate commit:

- An add-on whose on_start acquired resources but returned an invalid result was never cleaned up.
- A lifecycle option named like a Trainer parameter (for example log_bar) silently took it away from the Trainer. This is now a ValueError. Names read from **kwargs cannot be detected.
- add_on(instance) worked before P1-02 and raised AttributeError after it.
- Trainer.inference inside a batch hook erased the epoch logs, so the epoch had no loss and check_better was skipped.

## P1-03 changes

- `AddOnMerger(trainer_cls).resolve(*add_ons)` validates duplicates, missing and ambiguous providers, exclusive capabilities, conflicts and cycles, and returns a stable topological order. `Trainer.add_on` uses it before the first apply. Errors are `AddOnError`, a ValueError.
- Chained add_on calls check installed add-ons too but never move them. Add-ons that apply installs through a nested add_on are checked before the remaining ones are applied.
- Wrapping order and event order are documented in both guides and covered by a super chain test.

## Compatibility

- Installing the same add-on class twice is now an error, also for legacy add-ons. Distinct legacy classes that share a qualified name are still accepted.
- apply must return a subclass of its input, otherwise add_on raises TypeError.
- Built-in and undeclared add-ons keep the given order.

## Verification

Linux, CPython 3.11.18, no GPU, PyTorch 2.13.0 from PyPI, pins from requirements-cpu-py311.txt.

- Installed wheel, `python -I scripts/run_cpu.py`: 558 passed, 7 GPU skips, 1 deselection, coverage 81.71%. `_merger.py` and `_lifecycle.py` 100% in targeted runs.
- Merger and lifecycle tests also passed on PyTorch 2.5.1 (72 passed).
- Order was compared with brute force on 300 random five-node graphs.
- API imports, the lifecycle example and the strict bilingual docs build passed.

## Open

- WandBLoggerAddon and NeptuneLoggerAddon share the web_logger argument and attribute. Combining them is not rejected, because it was accepted before. P1-07 must separate them.
- MultiGPUAddon with lifecycle add-ons has not run on real processes (P1-05).

Next: review and merge P1-03. Then P1-04 and P1-05 can proceed independently.

---

# P1-02 — Typed add-on contract and lifecycle (2026-12-26, independent review pending)

Branch feat/p1-02-addon-contract from dev `ac1bc80d3c2ef87952f8a7efee49c17f5077f87d`. [Design](../design/phase-1.md). The user released the security hold for P1-02 on 2026-12-26. Main, PyPI and the security exit remain on hold. Do not start P1-03 before P1-02 is reviewed.

## Changes

- `AddOnSpec`: immutable ID and relationships, checked for well-formed values. Legacy apply-only classes, including ones outside AddOnBase, get their qualified class name. `Trainer.addon_specs()` keeps the order across chained add_on calls. Built-in add-ons declare IDs.
- `LifecycleAddon`: typed hooks driven by Trainer.run, one instance per Trainer. `TrainingContext` is a read-only snapshot. `HookResult` replaces the integer codes of #181 and carries a typed payload stored under the add-on ID, or a stop reason.
- `Trainer.request_stop(reason)` only sets a flag. It takes effect before the next nonempty batch. An epoch with unprocessed training or validation batches is not committed, so validation, scheduler, progress and check_better are skipped.
- Cleanup runs once in reverse order for add-ons whose on_start returned. Teardown errors are attached as notes and never replace the original error.
- `addon_state_dict` and `load_addon_state_dict` hold versioned state. All IDs and versions are checked before any add-on changes.

## Compatibility

- add_on still returns a subclass and apply is unchanged. If apply returns its input class, add_on now returns a new subclass so the spec does not leak into the base.
- Without lifecycle add-ons the training loop order is unchanged. With them, a nested run raises RuntimeError.
- run was split into run and the private _run_epochs. Subclasses that replace run without super emit no events. Direct run_epoch, run_batch and inference calls emit none either.
- MultiGPUAddon calls the base run inside each worker, so hooks fire per process with their rank. This was tested only with a mocked rank.

## Verification

Linux, CPython 3.11.18, PyTorch 2.13.0 and torchvision 0.28.0 from PyPI (no GPU), other packages pinned by requirements-cpu-py311.txt.

- `uv build --wheel`, reinstall, `python -I scripts/run_cpu.py`: 530 passed, 7 GPU skips, 1 deselection, coverage 81.12%. `_lifecycle.py` 100%. BERT download and web logger tests excluded as before.
- `python -I docs/verify_api_imports.py` and `python -I docs/examples/lifecycle_addon.py` on the wheel passed. Strict bilingual `docs/build_docs.py --channel dev` passed on Python 3.13 after fixing one docstring.
- Passing a dotted module name to `--cov` crashes the interpreter while importing torch, also for existing tests. Use a path.

## Open

- Relationships are declared but not validated, and there is no reordering. That is P1-03.
- StateManagerAddon does not save add-on state (P1-06). Stop requests are not coordinated across ranks (P1-05 and P1-07).
- The precision add-on still replaces run_batch. Its batch events work because run_epoch emits them.

Next: independent review of P1-02, then P1-03.

---

# Pillow audit exception (approved 2026-12-26)

PR #185 is merged into dev as `7b9b6bb13365c95e04b9ac3f68d8e35d99ff2de1`. Hosted CPU tests, builds and documentation publication passed on that commit. Only the Pillow advisory failed the audit.

The maintainer approved a 30-day exception for CVE-2026-137940 only, valid through 2027-01-25 UTC. The audit workflow enforces the date. See [approved exceptions](../design/security.md#approved-audit-exceptions). This is not approval for main, PyPI or the start of P1-02.

Next: independent re-review and the security exit decision. Adopt a fixed Pillow release and remove the exception when one appears.

---

# PR #185 review corrections (2026-12-26)

Start from PR #185 head `022001955cc71148563fbe140757b1c9ef565912`, branch fix/security-regression. Four review findings corrected and the Pillow crash mitigated. The user asked on 2026-12-26 to merge PR #185 into dev. Independent re-review pending; main, PyPI and P1-02 stay on hold.

- SchedulerChain rejected every chain checkpoint written by 0.7.6, even with the legacy opt-in, because state keys had to match exactly. It now requires only named fields, ignores torch-internal ones and takes missing current rates from the active child. The earlier migration test imitated legacy files using new-format state, so it missed this.
- Chains containing torch schedulers with total_iters but no eta_min (LinearLR) saved but failed to load. Both now work.
- Release gate: a version is pending until its tag exists, replacing the comparison with the previous push. A fix after a failed gate no longer needs another version change. Runs are serialized and retries skip identical files already on PyPI.
- The release tag is set to the published commit.

Environment: Linux, CPython 3.11.18, PyTorch 2.13.0 and torchvision 0.28.0 from PyPI (CUDA builds, no GPU; the PyTorch CPU index was not reachable). Other packages pinned by requirements-cpu-py311.txt.

- `python -m pytest tests/trainer/addons/test_security_checkpoint.py tests/trainer/addons/test_state_manager.py tests/schedulers -q`: 48 passed.
- `uv build --wheel`, clean environment, both `uv pip check` runs and isolated ECG/MRI import smoke before pytest passed. `python -I scripts/run_cpu.py` on the installed wheel: 483 passed, 7 GPU skips, 1 deselection, coverage 79.59%. Usual BERT download and web logger exclusions.
- Chain files saved by actual v0.7.6 code with torch 2.5.1 and 2.13.0, plus a new-format file saved with torch 2.5.1, all load with torch 2.13.0. These files are not committed.
- The version check script was run for 0.7.6 (not pending), 0.7.7 (pending) and an unreachable remote (fails). The workflow itself, including publish and tagging, has not run.
- Pillow CVE-2026-137940: the published PoC crashes Pillow 13.0.0 here (SIGFPE) and no fixed version exists. image_from_url now rejects 32-bit images containing INT32_MIN. No installed runtime or test package other than Pillow references ImageMath. This is a mitigation, not a fix: strict audit still fails, and no waiver was added.
- Hosted CPU CI on the four corrections (abd4929) passed on Linux and Windows, Python 3.11 and 3.12. GPU not run.

Next: verify dev after merging, independent re-review, and a maintainer decision on the Pillow advisory (wait for upstream or approve a time-bounded exception).

---

# Security Track follow-up — SEC-R01–R05 (2026-12-26)

Start from exact remote dev `9628e688f152859d4e4a458cc4f90f3be9ed2ba5`, source tree `c9635b35b4659536021fb4482d03f7f51950575b`. Focused branch fix/security-regression. Previous dev CI passed 449 CPU tests on Linux/Windows, strict audit reported one distinct unpatched Pillow advisory. See [follow-up acceptance](../design/security.md#follow-up-acceptance-sec-r01-through-sec-r05).

- R01/R02: data-only SchedulerChain state and restore into existing children with topology/progress checks; trusted raw legacy migration; Boolean-only legacy gate. Test before/at/after transitions and exhaustion, two optimizer groups, resumed model parameter trajectory, incompatible topology, invalid state and non-Boolean opt-in. No unsafe torch fallback and no atomic full-resume claim.
- R03: development support >=3.11.5,<3.13; 3.11/3.12 CPU CI on Linux/Windows. Range correction reflects NumPy 1.x wheel compatibility. Bilingual install guidance updated.
- R04/R05: metadata-derived all-groups/all-extras audit for both supported Python minors, isolated docs and individual extra checks, scheduled main/dev scans once workflow exists on default branch. Strict audit and CPU CI are prerequisite reusable workflows for version-changing main releases; no unpinned shell installer; unchanged version means no release. No actual release exercised.
- Local Linux CPython 3.11.18 and 3.12.16, PyTorch 2.13.0+cpu: `uv build --wheel`, reinstall wheel in each test environment, `uv pip check`, isolated import and ECG/MRI checks passed, wheel metadata >=3.11.5,<3.13. The same targeted installed-wheel selection passed 62 tests on each. Source regression selection initial two failures due only to assertions' regex (plural error message); corrected, 35 passed. Full local CPU selection, complete audit environment and hosted checks in progress.
- Commands: `python -I -m pytest tests/trainer/addons/test_security_checkpoint.py tests/trainer/addons/test_state_manager.py tests/schedulers tests/utils/test_security_image_io.py tests/models/foundations/test_security_bert.py tests/models/foundations/test_unet.py -q --import-mode=importlib --tb=short`; `uv run --no-project --with poetry-core==2.1.3 python scripts/security_groups.py OUTPUT`; strict audit of actual installed inventories. Existing historical CPU exclusions remain: 7 GPU skips, external URL image test deselected, BERT online download and web logger integrations excluded. No GPU, actual remote-model weights or service-training claim.
- Pillow: official GHSA remains unpatched and resolver cannot install >=13.1,<14. Do not weaken dependency constraints or audit failure, and do not dismiss alerts. Recheck upstream patch; maintainer exception separate from dev integration. Main/PyPI and P1-02 remain held pending security exit.

Next: confirm candidate checks, exact dev integration tree and hosted workflow results, record re-review and residual advisories. No main or PyPI authorization. Historical records below are preserved.

---

# Security Track — dev integration authorized; security exit HOLD (2026-12-26)

Start from remote dev/main `0ae4627898c79f26e9fce136850dc20adbca42e5`. [Security design](../design/security.md). P1-02 remains on hold until security exit review; P1-01 approval is historical and unchanged. Main and PyPI are approval-gated. A separate local worktree mirrors the verified remote source tree; preserve the previous documentation worktree. Candidate branch fix/security-baseline. On 2026-12-26 the maintainer approved Python >=3.11.5,<4 and explicitly authorized integration into dev via PR #184. This is not a security exception or authorization to release main/PyPI. Independent security exit review remains required.


## Candidate implementation and evidence

- Runtime: PyTorch 2.13.0+cpu / torchvision 0.28.0+cpu, Pillow 13.0.0, filelock 4.6.1, safetensors 0.8.0, pytest 9.2.0 / pytest-cov 7.1.0; approved Requires-Python >=3.11.5,<4. Separate docs Python 3.13.5.
- Code: safe weight loading on CPU; StateManager keeps existing filenames but writes torch serialization, legacy raw pickle requires explicit trusted opt-in. No unsafe automatic fallback. Validate all state deserialization before application, not atomic application. BERT safetensors and no remote code; restricted UNet loader. Size/pixel/frame-limited HTTP(S) image input, not an SSRF filter. Bilingual installation/security notes and focused tests.
- Wheel built with uv; clean isolated runtime imports and bundled ECG/MRI smoke before pytest; 60 compatible packages including installed wheel and torchvision. CPU test environment pip check 66 packages. Targeted source regressions 32 passed (StateManager, security tests and UNet). Actual BERT 5.27.1 offline model construction passed; W&B 0.17.9/Neptune 1.14.0.post2/protobuf 5.29.6 import and pip check passed. Credential-dependent service calls, GPU and online model downloads not tested.
- Initial installed-wheel full CPU run was killed (exit 137) at 31%. The same test selection subsequently passed as separate processes: **449 passes, 7 GPU skips, 1 historical URL deselection**, plus nine subtests; accumulated coverage 2,524/3,175 (79.50%), above 75% and below 80% target. Initial nn_night/NestedUNet OOM recovered with no_grad for large forward-only shape/exception tests, retaining shapes, training/eval modes and assertions; no added exclusions. No tests in tests/cli and __init__.py from initial split were not actual failures. Local single-process full-suite re-run also hit exit 137 after 46%; hosted runs below completed successfully.
- Docs Python 3.13.5 clean install, pip check, Sphinx strict bilingual build passed: 597 HTML pages, 68,206 links/assets, 73 modules, 121 distinct declarations, 291 entries, 63 curated API pages/language. Local browser launch unavailable (Chromium wrapper exists, executable missing); hosted desktop/mobile smoke pending. Local installed-wheel API check passed 61 curated imports, 279 module/export entries (111 declarations), explicit legacy/optional exclusions; every six executable example scripts and all three publication staging tests passed. Hosted browser/guide check subsequently passed.
- Dependency audit installed inventory: CPU 65, BERT 79, combined optional 120, dev 110 packages each have the same unpatched Pillow CVE-2026-137940 / GHSA-rr9w-vmjp-9cg9. Docs 34 packages: zero known findings. Initial docs audit detected docutils CVE-2026-144963 and CVE-2026-144966, resolved by docutils 0.23.2 in isolated Python 3.13. Audit returns nonzero on unresolved findings, no waivers. GitHub settings/alerts not dismissed or modified. Audit tool environment separate.
- Verification commands: `uv build --wheel`; `uv pip check --python <target>`; `python -I scripts/run_cpu.py`; `python -I -m pytest <module> --import-mode=importlib`; `python docs/build_docs.py --channel dev`; `python -I scripts/security_inventory.py audit-requirements.txt`; `pip-audit --strict --no-deps --disable-pip --format json --desc off --progress-spinner off -r audit-requirements.txt -o audit-report.json`.
- CPU constraints built from previous reproducible pins updated together, resolved using `uv pip compile <input> --python-version 3.11.18 --python-platform linux|windows --torch-backend cpu --no-annotate --no-header`; CPU torch pair separately installed from official CPU index and exact pins, identical resolution at Linux 3.11.5. No TLS checks disabled.
- Remote candidate b7347ca deployed only to fix/security-baseline; [draft PR #184](https://github.com/zae-park/zae-engine/pull/184) targets dev. [Hosted audit](https://github.com/zae-park/zae-engine/actions/runs/51953630873) completed: docs clean; CPU, BERT, web_log and dev each report one known vulnerability and deliberately fail. [Build](https://github.com/zae-park/zae-engine/actions/runs/51953630895) passed; [CPU](https://github.com/zae-park/zae-engine/actions/runs/51953630869) and [docs preview](https://github.com/zae-park/zae-engine/actions/runs/51953630897) in progress when checked. Main/dev still match initial baseline.
- Final pre-merge PR head 2012e6f: [Ubuntu/Windows full CPU CI](https://github.com/zae-park/zae-engine/actions/runs/51953876606) PASS on both (449 passed, 7 GPU skipped, 1 historical deselection, 3 warnings, 9 subtests; 79.50% Ubuntu and 79.37% Windows; offline BertModel construction passed). [Build](https://github.com/zae-park/zae-engine/actions/runs/51953876530) PASS for Python 3.11/3.12; [documentation preview](https://github.com/zae-park/zae-engine/actions/runs/51953876578) PASS including browser and executable examples; publish skipped on PR. [Security audit](https://github.com/zae-park/zae-engine/actions/runs/51953876558) docs PASS, four other jobs deliberately fail on one known vulnerability each. No new waiver.
- Next: verify exact merged dev SHA, post-merge CPU, build, documentation publication and audit. Independently review scope and the known unpatched risk; decide remediation or time-bounded exception explicitly. Do not start P1-02, merge main or increment/PyPI publish before security exit and approval. Stable 0.7.6 remains unchanged.

---

# P1-01 — Independent re-review PASS (approved 2026-12-26)

Reviewed dev `e1f1ab3a6e82292752b700f4f81c572fd94142e5`. See the [independent re-review and approval](p1-01-review.md). The R01–R05 corrections are accepted and the P1-01 gate is released.

**Historical next action (now held by Security Track above): implement P1-02 (typed Add-on contract and lifecycle) from refreshed dev, following [the design](../design/phase-1.md).** Use core committed progress for context snapshots. P1-03 remains subsequent to P1-02 review. Phase 1 exit, real GPU verification, integration exclusions and 80% coverage target remain open.

Approval-only update via GitHub connector (no local code changes or independent test rerun); reviewed existing source/regression tests and hosted CI conclusions. No main or Pages deployment.

Parallel documentation work: see [documentation overhaul](documentation-overhaul.md). It is independent of the P1-02 implementation gate.

The historical implementation records and their then-current HOLD instructions below are preserved; this approval supersedes their P1-01 hold.

---

# P1-01 · Independent review HOLD · R01–R05

2026-12-23 · Base dev 65a6ebaa94c9297f0257764cce2dd847fc06f9b2 · branch fix/p1-01-review · implementation febfd321179e3f1f72fca2c241f8c48d49810834

**Next action: independent re-review. Keep P1-02 on hold until approval.** The earlier implementation record and Phase 0 installation recipe follow below.

## Corrections

- R01. Derive the displayed training epoch from completed progress and the zero-based checkpoint index from committed progress minus one. Empty passes still use a loop attempt. Starting at legacy epoch 4, alternating empty and valid passes across two calls now yield checkpoint indices 3, 4, 5.
- R02. A nonempty completed epoch advances the epoch scheduler once after validation even when every optimizer update returns False. A batch scheduler advances only for successful updates. Empty passes advance neither. Tests cover both policies with validation and explicit custom kwargs. For update-driven schedules select batch mode. Some PyTorch epoch schedulers may warn if the first pass has no optimizer step.
- R03. Skip None and empty top-level containers. For tensors nested in dictionaries, tuples or lists, require at least one non-scalar tensor and all leading dimensions zero to skip. Preserve mixed annotations, scalar-only and metadata-only tasks, and nonzero batch size with zero features. Override _empty_batch for task-specific axes. This is a detection rule, not a change to device transfer.
- R04. Keep log reset, metric computation and metric update within the mode restoration boundary. Direct run_epoch failures restore both entry modes without undoing completed updates.
- R05. Automatic SchedulerChain transitions now reuse each child's initial rates and keep the final rates on exhaustion. Previously transitions skipped the first rate and the last step extrapolated. The two-group test compares every optimizer rate and get_last_lr across lengths 2, 3, 1, 1. Another test covers a single one-step schedule. Explicit step(epoch) still forwards to the selected child. Replay of older runs can differ at boundaries.

Public Trainer.add_on, AddOnBase.apply and custom step signatures are unchanged. Existing legacy subclass and add-on regression tests remain in the suite. See [English](../../zae_engine/trainer/README_trainer.md) and [Korean](../../zae_engine/trainer/README_trainer-ko.md) notes.

## Local verification

Windows x64, CPython 3.11.8, torch 2.5.1+cpu and torchvision 0.20.1+cpu. Dependency pins and test selection unchanged.

- `python -m pytest tests/trainer tests/schedulers --ignore=tests/trainer/addons/test_web_logger.py -W error::UserWarning -q --tb=short` with OMP_NUM_THREADS=2. Before corrections 9 failed, 51 passed, 6 skipped. After corrections 60 passed, 6 skipped. StateManager torch.load FutureWarning remains.
- `uv build --wheel`, new .baseline/review01 environment using the recipe below with an explicit interpreter. Both uv pip checks passed (59 runtime and 65 test-environment packages). Public imports, CLI module and ECG/MRI loading succeeded before installing pytest. Wheel SHA-256 FBA33C3F2A0D09FAEAE4C2AE8F9C5ED54CA3A1390C585BAC98C28D494B4BBDC9.
- `python -I scripts/run_cpu.py` from the installed wheel passed 428 tests, 0 failures, 7 GPU skips, 1 deselection and 4 warnings in 66.34 s. Statement coverage 2,434/3,122 (77.96%), above 75% and below the 80% target. URL image deselected. Downloaded BERT and web logger integrations excluded before collection. CUDA and multi-GPU unverified.

## Hosted checks for R01–R05

[Unittest](https://github.com/zae-park/zae-engine/actions/runs/51115356359) on dev e6faaa8626718eaf92ad810f780712c9812ae8b2 passed both Python 3.11 installed-wheel jobs. Each had 428 passes, 0 failures, 7 skips, 1 deselection, 4 warnings and a successful offline BertModel construction.

| Runner | Covered statements | Coverage | Test time |
| --- | --- | --- | --- |
| [Windows](https://github.com/zae-park/zae-engine/actions/runs/51115356359/job/157846343611) | 2,431 / 3,122 | 77.87% | 58.35 s |
| [Ubuntu](https://github.com/zae-park/zae-engine/actions/runs/51115356359/job/157846344035) | 2,441 / 3,122 | 78.19% | 43.85 s |

[Build](https://github.com/zae-park/zae-engine/actions/runs/51115356325), [documentation build](https://github.com/zae-park/zae-engine/actions/runs/51115356182) and [W&B login](https://github.com/zae-park/zae-engine/actions/runs/51115356504) also passed. Python 3.10 is build-only. Production Pages publication and logger integration remain unverified. Independent re-review is still required.

---

# P1-01 · Core execution contract

2026-12-23 · [Design](../design/phase-1.md) · [Roadmap](../../TODO.md) · [Phase 0 approval](phase-0-review.md)

Started from refreshed dev 3af58e5679682c1690b0965f14c8811248825da6. Implementation f49ee1a7df5ac63d5cd68ed7c773653529e5e2c1 on feat/p1-01-core. Integration target dev. **Independent review pending. Do not start P1-02 until approval.**

## Changes and compatibility

- Kept Trainer.add_on returning a subclass, AddOnBase.apply, public imports and step dictionaries. Added overridable batch transfer, forward/loss, backward, clipping, update and scheduler methods. Logging and check_better remain overridable. See the [English](../../zae_engine/trainer/README_trainer.md) and [Korean](../../zae_engine/trainer/README_trainer-ko.md) migration notes.
- ProgressChecker exposes completed_epochs, consumed_batches and optimizer_updates. Existing get_epoch/get_step remain one-based. Count successfully logged batches including validation and inference. An update remains counted if later scheduling or logging fails. None and empty batches do not commit. A nonempty training pass still completes when a policy skips an optimizer update.
- Optional scheduler, explicit skip, per-update scheduling and validation-first epoch scheduling are covered. ReduceLROnPlateau receives explicit metrics or current loss. Custom step kwargs are preserved, including exceptions. Mode restoration covers validation and inference failures. Commit progress before calling check_better with the legacy zero-based index.
- Scheduler tests now call the optimizer before scheduling. Escalating UserWarning exposed an extra first-child step during SchedulerChain construction. Restoring the first cached rates removes that step. The first learning rate may differ from old experiments. Nonempty inference fixtures no longer randomly select zero samples. Dedicated tests cover empty input.
- Overrides bypassing super must implement their own skipped hooks and counters. PrecisionMixerAddon still replaces run_batch. No precision, distributed, checkpoint format, add-on protocol or lifecycle redesign is included.

## Verification

Windows x64, CPython 3.11.8, uv 0.14.0, torch 2.5.1+cpu, torchvision 0.20.1+cpu. No dependency or CI selection changes.

1. Ran `python -m pytest tests/trainer tests/schedulers --ignore=tests/trainer/addons/test_web_logger.py -W error::UserWarning -q --tb=short` with OMP_NUM_THREADS=2. Final result 44 passed, 6 GPU skips, one existing StateManager torch.load FutureWarning.
2. Rebuilt with `uv build --wheel` and used the Phase 0 recipe below with a new .baseline/p101 environment and explicit uv --python target. Both uv pip checks passed (59 then 65 packages). Before pytest installation the isolated imports, CLI module and ECG/MRI smoke checks passed. Local wheel SHA-256 E451DFAE7F2B84076B9F09BEC31502A0B1D60F5FA2C8024EFDA8E5CA875B4A12.
3. Ran `python -I scripts/run_cpu.py` against site-packages. 412 passed, 0 failed, 7 skipped, 1 deselected, 4 warnings in 70.60 s. Statement coverage 2,408/3,101 (77.65%) for zae_engine, above 75% and below the 80% target. No scheduler ordering warning. Existing tensor copy, mask type and checkpoint warnings remain.
4. GPU skips include nested autoencoder, precision and multi-GPU tests. URL image deselected. BERT downloads and web loggers excluded before collection. GPU gate remains pending. The full pretrained BERT tests remain excluded even though offline backend construction passed.

### Hosted verification on dev 53787c1fcce89914df3e90aa5c26bfedb85343cc

[Unittest](https://github.com/zae-park/zae-engine/actions/runs/51104033741) passed both Python 3.11 installed-wheel jobs with 412 passes, 0 failures, 7 GPU skips, 1 deselection and 4 warnings per runner. Both instantiated BertModel offline.

| Runner | Covered statements | Coverage | Test time |
| --- | --- | --- | --- |
| [Windows](https://github.com/zae-park/zae-engine/actions/runs/51104033741/job/157806529152) | 2,410 / 3,101 | 77.72% | 54.16 s |
| [Ubuntu](https://github.com/zae-park/zae-engine/actions/runs/51104033741/job/157806530238) | 2,407 / 3,101 | 77.62% | 96.29 s |

[Build](https://github.com/zae-park/zae-engine/actions/runs/51104034876) passed on Python 3.10 and 3.11. Python 3.10 is build-only. [Documentation](https://github.com/zae-park/zae-engine/actions/runs/51104033630) and [W&B login](https://github.com/zae-park/zae-engine/actions/runs/51104033623) passed. Production Pages and logger integrations were not exercised. These checks do not constitute independent approval.

## Next action

Independently review P1-01, especially skipped updates, custom schedulers, changed initial chain rate, legacy overrides and checkpoint order. P1-02 remains blocked. The following reproduction recipe and results are historical Phase 0 records.

---

# Phase 0 · Baseline recovery

2026-12-21 · dev (prepared on chore/baseline-recovery) · base dev/main 69422c506bd58e7a9908affa9023bfa4f4858eb4

[Roadmap](../../TODO.md) · [Working agreement](../../AGENTS.md) · [Audit and unfinished code](phase-0-audit.md) · [PR inventory](pull-requests.md)

## Implementation

- Built zae-engine 0.7.6 with poetry-core 2.1.3. Declared runtime torch >=2.5.1,<3, numerical, parquet and state dependencies. Removed the forced CUDA 11.7 sources. The CPU snapshot uses NumPy 1.26.4. Refresh pins together and validate the resulting wheel in a fresh environment.
- Deferred transformers to bert_base and web clients to logger access. Install zae-engine[bert] or zae-engine[web-log] for those integrations. The old web_log dependency group is now an extra. Pretrained torchvision models and the DDPM example require a compatible torchvision installation.
- Removed the accidental pytest dependency from nibabel.testing by reading nibabel's packaged MRI sample directly. The smoke check runs before pytest is installed.
- Recovered ProgressChecker.set_epoch from feat/trainer. Seven tests cover restore, invalid values, increments and reset. No full resume or signal handling claim.
- Replaced five empty loss and metric tests. Corrected GIoU keyword forwarding to giou after reproducing a missing img1 TypeError. Interval identity, binary-label cases and MSE are covered. Generalized IoU on disjoint intervals and mIoU class range/zero handling still need review.
- Added isolated wheel tests, XML coverage and CI artifacts. An early run measured the checkout instead of the wheel and reported 0%. The runner now targets the imported package directory and rejects a source checkout.

## Reproduction

Use a fresh checkout with CPython 3.11 and uv 0.14.0 on PATH. Run from the repository root. Use the explicit environment interpreter for the smoke check and suite. In Bash replace the PowerShell interpreter assignment with py=.venv/bin/python and omit the leading ampersands.

```powershell
uv build --wheel
uv venv .venv --python 3.11
$py = ".venv/Scripts/python.exe"
uv pip install --no-deps --index-url https://download.pytorch.org/whl/cpu torch==2.5.1+cpu
uv pip install -c requirements-cpu-py311.txt dist/zae_engine-0.7.6-py3-none-any.whl
uv pip check
& $py -I -c "import zae_engine, zae_cli.main; from zae_engine.utils.io import example_ecg, example_mri; example_ecg(); example_mri(); print(zae_engine.__file__)"
uv pip install --no-deps --index-url https://download.pytorch.org/whl/cpu torchvision==0.20.1+cpu
uv pip install -r requirements-cpu-py311.txt
uv pip check
& $py -I scripts/run_cpu.py
```

## Validation matrix

| Environment | Scope | Evidence |
| --- | --- | --- |
| Windows x64, CPython 3.11.8, torch 2.5.1+cpu, torchvision 0.20.1+cpu | Local CPU baseline | Clean install, runtime checks and tests below |
| Ubuntu and Windows, Python 3.11, same CPU pair | CI test jobs | Passed on e09b243, Ubuntu 76.93% and Windows 77.22% |
| Ubuntu, Python 3.10 and 3.11 | CI build jobs | Both wheel builds passed on e09b243 |
| CUDA, multi-GPU, other Python/PyTorch pairs | Outside verified matrix | Unverified |

The Python metadata range ^3.10 is broader than the tested combination. The CPU snapshot is a set of exact versions, not a universal lock. Documentation builds passed. Production publishing and Poetry development groups remain unverified.

## Local results

Both uv pip checks passed (59 runtime packages, 65 with test tools and torchvision). Isolated import resolved to site-packages. CLI module, ECG and MRI sample loading passed. MRI shape was (128, 96, 24, 2).

Final installed-wheel run on 2026-12-21 completed in 62.06 s. **392 passed, 0 failed, 7 skipped, 1 deselected, 7 warnings**. Statement coverage for zae_engine was **76.93%** (2,337 of 3,038). The provisional CI floor is 75%. Historical target #109 remains 80%. The runner was renamed from test_cpu.py to run_cpu.py after the run to prevent accidental pytest collection. Only its usage text changed.

- GPU skips cover one nested autoencoder, five precision cases and one multi-GPU case.
- The URL image test was deselected. BERT download and web logger modules were excluded before collection and are outside these counts.
- Warnings concern tensor copy construction, attention mask type mismatch, scheduler ordering and torch.load defaults. Review checkpoint loading and scheduler state during Phase 1.
- Reproduced failures fixed here include the pytest runtime import and GIoU binding. No remaining failures in the selected suite. Workflow YAML parsed locally. See [hosted results](CI.md) for the independent runner checks.

Local wheel SHA-256 was 0076B01FC94C52C8BC8C7E30E90DD90BA834F10DCDF54598D226D353CF868FD6.
