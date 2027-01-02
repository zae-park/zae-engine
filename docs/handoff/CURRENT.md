# Review for 1.1.0 (2027-01-02)

Branch: fix/review-1.1.0, started from dev `182bb3968`. The review covered everything since v1.0.0.

- An MLflow server that cannot be reached at the start stopped the training for 246 seconds without a message. Now run raises within a minute and names the address, without a password in it. MLFLOW_HTTP_REQUEST_MAX_RETRIES and MLFLOW_HTTP_REQUEST_TIMEOUT of the user stay.
- Without a home directory, recording for zae watch stopped the training. Now it warns. zae watch asks for ZAE_WATCH_DIR, and a command of a scheduler runs unrecorded.
- Checkpoints load with other recorders (MLflow, W&B, WatchAddon) than they were written with. Other add-ons with a state still have to match.
- zae watch parses the values of steps only for charts. The list of 200 long runs took 0.5 instead of 2.5 seconds.
- The keys of zae watch need English input. A table of Korean letters was tried and removed: the user saw that it does not work well on Windows, and does not want a hard-coded solution.
- The progress and the log of zae watch have a box each (branch fix/watch-keys). In one box, they looked like one log.

Next: pull request from dev to main for 1.1.0, which is also the first run of the new CI triggers for pull requests.

---

# zae watch on Windows (2027-01-02)

Branch: fix/watch-steps, started from dev `1f86377d1`.

- The user tried zae watch in the Windows terminal (cmd): charts, all keys, closing and opening the screen again, and the stop work.
- Two problems were found and fixed. By steps, the charts had no validation, because epochs were recorded without their step. A stopped run showed the last completed epoch instead of the one it was in.
- Records of earlier development versions show no validation by steps.

Next: independent review of the changes since 1.0.0, then the pull request from dev to main for 1.1.0.

---

# CI triggers (2027-01-02)

Branch: fix/ci-triggers, started from dev `747970240`, which includes feat/log-every.

- Each commit was tested on its branch and again on dev, and twice on main. Now a branch runs 2 of the 5 environments, dev none, a pull request all, and the release all. AGENTS.md has the rules.
- The security audit also runs for branches that change dependencies. The weekly audit of main and dev stays.
- The badge of the README is the one of the release, which contains the tests. Unittest no longer runs on main by itself.
- Not tried yet: the runs for a pull request and a release. Look at them in the pull request from dev to main for 1.1.0.
- The user decided against a training in the background for now. If it is built, it should use async and await.

---

# Trainer.set_log_every (2027-01-02)

Branch: feat/log-every, started from dev `607fb4601`, which includes feat/mlflow.

- set_log_every(N) writes the means of every N batches of a training pass or of the test mode. It is off by default, and the output is then unchanged.
- It is a method rather than an argument at the request of the user. So classes and add-ons of users that have a log_every of their own keep working.
- The GPU tests passed on dev `607fb4601`, before this branch ([run](https://github.com/zae-park/zae-engine/actions/runs/53266817315)): 297 passed, 20 skipped. 19 need native bf16, and one the mlflow extra, which Kaggle does not install. The CPU tests cover it.

---

# MLflow (2027-01-01)

Branch: feat/mlflow, started from dev `3df6e262d`. The GPU tests passed on that commit ([run](https://github.com/zae-park/zae-engine/actions/runs/53180653577)): 296 passed, 19 skipped without native bf16. They have no test with zae watch.

- The mlflow extra has the whole package, because mlflow-skinny cannot write to a local file, and MLflow 3.19 refuses the former directory mlruns. Versions before 3.18 have known vulnerabilities. The new dependencies have none (pip-audit).
- zae_engine/trainer/addons/mlflow_logger.py sends values from a thread. MLflow tries for minutes if a server is gone, and refuses a whole request for one bad name. Waiting values are limited to 200,000.
- The user asked for simpler arguments. Trainer keeps its own arguments, and the method set_mlflow of the add-on takes experiment, run_name, hparams and tracking_uri. The add-on finds the usual hyperparameters itself, and the distance of logged points grows with the number of batches instead of a setting.
- WandBLoggerAddon got set_wandb in the same way, at the request of the user. The argument web_logger still works. Both use _trainer_methods of LifecycleAddon.
- PrecisionMixerAddon got set_precision, also at the request of the user. The argument precision still works.
- The experiment is given to the run, not set with mlflow.set_experiment, which would change later runs of other code.
- With a server, MLflow prints an emoji before it ends a run. Consoles and files with cp949 cannot show it, so the run is then ended without printing.
- Checked by hand with a real server: stopped for 3 seconds and started again, all 150 values arrived in order. Stopped for good, training finished, and run returned after one minute with a warning. Two processes wrote one run. Cost: about 0.5 ms per step on the CPU for 4000 steps without any work, including start and end.
- Not checked: a remote server, Databricks, GPUs, and the browser on Windows.

---

# Release 1.0.0 (2027-01-01)

Released from `26c41cd2a`, a fast-forward of main to dev: PyPI, tag v1.0.0 and the stable documentation. The user approved that the push bypassed the rule of main that asks for a reviewed pull request.

- All gates of the release passed. The GPU tests passed on dev `63fd7331c` ([run](https://github.com/zae-park/zae-engine/actions/runs/53165414379)) and on main ([run](https://github.com/zae-park/zae-engine/actions/runs/53169525931)), each with 296 passed and 19 skipped on two Tesla T4, which have no native bf16.
- A new environment with zae-engine 1.0.0 from PyPI (Python 3.12, PyTorch 2.16.0, NumPy 2.6.0) ran all 11 examples of the documentation, zae doctor, and Trainer.smoke followed by run on the CPU.

Next: feat/watch was merged into dev on 2027-01-01, which raised the version to 1.1.0. Check zae watch by hand in a Windows terminal, run the GPU tests once on dev, then ask for the release. The Pillow exception ends on 2027-01-25. Without a fixed Pillow release, later releases are blocked from then on.

Records up to release 0.10.0 are in [HISTORY.md](HISTORY.md).

## Wheel recipe

These are the steps of [unittest_badge.yml](../../.github/workflows/unittest_badge.yml), which also installs the optional extras. Use a fresh checkout with uv. On Windows, the interpreter is `.venv/Scripts/python.exe`.

```bash
uv build --wheel
uv venv .venv --python 3.11
py=.venv/bin/python
uv pip install --python "$py" --no-deps --index-url https://download.pytorch.org/whl/cpu torch==2.13.0+cpu
uv pip install --python "$py" -c requirements-cpu-py311.txt dist/*.whl
uv pip check --python "$py"
"$py" -I -c "import zae_engine, zae_cli.main; print(zae_engine.__file__)"
uv pip install --python "$py" --no-deps --index-url https://download.pytorch.org/whl/cpu torchvision==0.28.0+cpu
uv pip install --python "$py" -r requirements-cpu-py311.txt
"$py" -I scripts/run_cpu.py
```

---

# zae watch (2027-01-01)

Branch: feat/watch, started from dev `15454f68`. Version 1.1.0. Do not merge it into dev before 1.0.0 is released.

- zae_engine/trainer/addons/watch.py writes, zae_cli/modules/watch reads. They share only the files, so that the command does not import PyTorch: events.jsonl (append only), status.json (replaced every 0.5 seconds), run.lock (held while the run lives, which tells a killed run from a slow one), stop (a request of the screen), and for launched programs output.log and exit.json.
- ZAE_WATCH=1 adds the recorder to Trainer.run without installing the add-on, so that checkpoints do not change. ZAE_WATCH_RUN is set by the command for the directory of a launched program. Later trainers of the same program get the suffix -2, -3 and so on, and the screen follows them.
- launch.py starts a small process that waits for the program and writes its exit code. It is independent of the terminal.
- Without a terminal, zae watch COMMAND becomes the command itself (exec), so that schedulers get its output, exit code and signals.
- A stop is only offered if it reaches every process: with one process, or with MultiGPUAddon.
- Checked together with 1.0.0: Trainer.smoke leaves no record, and a record does not make run keep outputs. Recording costs about 0.07 ms per step on the CPU. Before the first batch of an epoch, the screen showed the last batch of the epoch before, which is fixed on fix/watch-progress.
- Not checked: keys and the background process in a real Windows terminal (the tests of the launcher run there), macOS, and a home directory on a network drive.

---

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
