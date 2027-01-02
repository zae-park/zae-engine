import os
import pickle
import platform
import zipfile
from importlib import metadata
from typing import Optional, Type

import safetensors.torch
import torch
import torch.distributed as dist

from .._lifecycle import AddOnSpec
from .._checkpoint import (
    CheckpointError,
    atomic_path,
    load_model_state,
    model_state,
    read_checkpoint,
    plain_names,
    rng_state,
    set_rng_state,
    snapshot,
    write_checkpoint,
)
from .core import AddOnBase, T


def _package_version() -> str:
    try:
        return metadata.version("zae-engine")
    except metadata.PackageNotFoundError:
        return "unknown"  # running from a source tree


def _type_name(value) -> Optional[str]:
    return None if value is None else f"{type(value).__module__}.{type(value).__qualname__}"


class StateManagerAddon(AddOnBase):
    """
    Add-on to manage model, optimizer, and scheduler state.

    This add-on provides functionality for saving and loading the state of the model,
    optimizer, and scheduler during training. It supports `.ckpt` and `.safetensor`
    formats for storing model weights.

    Two kinds of files are separate:

    - The best model. model.<save_format>, optimizer.zae and scheduler.zae are replaced whenever the loss improves.
    - The resumable checkpoint. resume.ckpt holds everything needed to continue after the last saved epoch.

    Parameters
    ----------
    save_path : str
        Path to the directory where the model, optimizer, and scheduler states will be saved.
    save_format : str, optional
        Format to save the model state, either 'ckpt' or 'safetensor'. Default is 'ckpt'.
    checkpoint_every : int, optional
        Write resume.ckpt after every given number of completed epochs. Default is 0, which never writes it
        automatically.

    Methods
    -------
    save_checkpoint(filename=None)
        Write a resumable checkpoint.
    load_checkpoint(filename=None, strict=True)
        Restore a resumable checkpoint completely, or leave the trainer unchanged.
    save_state()
        Save the state of the model, optimizer, and scheduler.
    load_state(allow_legacy_pickle=False)
        Load trusted state files using restricted loading by default.
        Explicitly opt in only for trusted legacy optimizer/scheduler pickle files.
    save_model(filename: str)
        Save the model's state dictionary to a file.
    save_optimizer()
        Save the optimizer's state dictionary.
    save_scheduler()
        Save the scheduler's state dictionary.

    Notes
    -----
    This add-on automatically saves the model state whenever a better state is
    detected during training based on loss.

    Each file is replaced only after it was written completely. A failed write keeps the previous file.

    Files use the names of the model without torch.compile. They fit the model whether it is compiled or not.

    Resuming continues after the last saved epoch. Results match an uninterrupted run if the model, data and
    operations are deterministic. States of a DataLoader's own generator, persistent workers and loss histories
    are not saved. In-memory best weights are not saved either, but the best model file remains. If epochs are
    repeated after resuming, because checkpoint_every is above 1, they may replace a better model file.

    Examples
    --------
    Continue an interrupted training of 5 epochs:

    >>> import os, tempfile
    >>> import torch
    >>> from zae_engine.trainer import Trainer
    >>> from zae_engine.trainer.addons import StateManagerAddon
    >>> class Task(Trainer):
    ...     def train_step(self, batch):
    ...         return {"loss": self.model(batch).square().mean()}
    ...
    ...     def test_step(self, batch):
    ...         return self.train_step(batch)
    ...
    >>> folder = tempfile.mkdtemp()  # for example "./checkpoints"
    >>> def train(until):
    ...     model = torch.nn.Linear(2, 1)
    ...     optimizer = torch.optim.Adam(model.parameters())
    ...     trainer = Task.add_on(StateManagerAddon)(
    ...         model, "cpu", "train", optimizer, save_path=folder, checkpoint_every=1
    ...     )
    ...     if os.path.exists(os.path.join(folder, "resume.ckpt")):
    ...         trainer.load_checkpoint()
    ...     done = trainer.progress_checker.completed_epochs
    ...     trainer.run(n_epoch=until - done, loader=[torch.ones(4, 2)] * 3)
    ...     return done, trainer.progress_checker.completed_epochs
    ...
    >>> train(until=2)  # interrupted here
    (0, 2)
    >>> train(until=5)
    (2, 5)
    """

    addon_spec = AddOnSpec("zae.state_manager", provides={"checkpoint"})

    def __init__(self, save_path: str, save_format: str = "ckpt", checkpoint_every: int = 0):
        self.save_path = save_path
        self.save_format = save_format
        self.checkpoint_every = checkpoint_every

    @classmethod
    def apply(cls, base_cls: Type[T]) -> Type[T]:
        class TrainerWithStateManager(base_cls):
            def __init__(self, *args, **kwargs):
                self.save_path = kwargs.pop("save_path")
                self.save_format = kwargs.pop("save_format", "ckpt")
                self.checkpoint_every = kwargs.pop("checkpoint_every", 0)
                if self.save_format not in ("ckpt", "safetensor"):
                    raise ValueError(f"save_format must be 'ckpt' or 'safetensor', got {self.save_format!r}.")
                if type(self.checkpoint_every) is not int or self.checkpoint_every < 0:
                    raise ValueError("checkpoint_every must be a nonnegative integer.")
                self._at_commit = False
                super().__init__(*args, **kwargs)
                os.makedirs(self.save_path, exist_ok=True)

            def check_better(self, cur_epoch: int, cur_loss: float) -> bool:
                is_better = super().check_better(cur_epoch, cur_loss)
                if is_better:
                    with self._whole_state():
                        self._on_main(self.save_state)
                return is_better

            def _run_epochs(self, *args, **kwargs):
                if self.checkpoint_every:
                    self._check_processes()  # before training instead of after the first epoch
                super()._run_epochs(*args, **kwargs)

            def _epoch_committed(self) -> None:
                super()._epoch_committed()
                if self.checkpoint_every and self.progress_checker.completed_epochs % self.checkpoint_every == 0:
                    self._at_commit = True
                    try:
                        self.save_checkpoint()
                    finally:
                        self._at_commit = False

            def _on_main(self, action) -> None:
                """Write files from one process only."""
                if self._distributed is None:
                    action()
                else:
                    self._distributed.on_main(action)

            def _check_processes(self) -> None:
                initialized = dist.is_available() and dist.is_initialized()
                if not self._several_processes and initialized and dist.get_world_size() > 1:
                    raise CheckpointError("Resumable checkpoints of distributed training need MultiGPUAddon.")

            def _unwrapped_model(self) -> torch.nn.Module:
                wrappers = (torch.nn.DataParallel, torch.nn.parallel.DistributedDataParallel)
                return self.model.module if isinstance(self.model, wrappers) else self.model

            def _amp_scaler(self) -> Optional[torch.amp.GradScaler]:
                scaler = getattr(self, "scaler", None)
                return scaler if isinstance(scaler, torch.amp.GradScaler) else None

            def _checkpoint_state(self) -> dict:
                """Copy of everything that load_checkpoint restores."""
                with self._whole_state():
                    return self._whole_checkpoint_state()

            def _whole_checkpoint_state(self) -> dict:
                scaler = self._amp_scaler()
                rng = snapshot(rng_state(self._rng_devices()), "rng")
                others = self._other_rng if self._distributed is None else self._distributed.all_gather(rng)[1:]
                return {
                    "model": snapshot(model_state(self._unwrapped_model()), "model"),
                    "optimizer": None if self.optimizer is None else snapshot(self.optimizer.state_dict(), "optimizer"),
                    "scheduler": None if self.scheduler is None else snapshot(self.scheduler.state_dict(), "scheduler"),
                    "scaler": None if scaler is None else snapshot(scaler.state_dict(), "scaler"),
                    "progress": self.progress_checker.state_dict(),
                    "best_loss": float(self.loss_buffer),
                    "rng": rng,
                    "rank_rng": list(others),
                    "addons": snapshot(self.addon_state_dict(), "addons"),
                    "meta": self._checkpoint_meta(),
                }

            def _rng_devices(self) -> list:
                """Devices whose random states belong to this process."""
                devices = [torch.device(device) for device in self.device]
                return devices[:1] if self._several_processes else devices

            def _checkpoint_meta(self) -> dict:
                return {
                    # These must match when loading.
                    "optimizer": _type_name(self.optimizer),
                    "scheduler": _type_name(self.scheduler),
                    "scheduler_step_on_batch": bool(self.scheduler_step_on_batch),
                    "precision": getattr(self, "active_precision", "fp32"),
                    # These only describe the origin of the file.
                    "versions": {
                        "zae_engine": _package_version(),
                        "torch": str(torch.__version__),
                        "python": platform.python_version(),
                    },
                }

            def save_checkpoint(self, filename: Optional[str] = None) -> str:
                """
                Write a resumable checkpoint and return its path.

                It covers the model, optimizer, scheduler, gradient scaler, progress counters, best loss, random
                states and lifecycle add-on states. Call it between runs. During a run, use checkpoint_every.
                It raises CheckpointError after a run that ended inside an epoch, because training always
                continues from the end of an epoch.

                Parameters
                ----------
                filename : str, optional
                    Target file. Default is resume.ckpt in save_path.

                Notes
                -----
                In a script started with torchrun, only rank 0 writes the file. Other ranks do not wait for it.
                """
                self._check_processes()
                if self._run_state is not None and not self._at_commit:
                    raise CheckpointError("save_checkpoint cannot be called during a run. Use checkpoint_every.")
                filename = os.path.join(self.save_path, "resume.ckpt") if filename is None else os.fspath(filename)
                if self._partial_epoch:
                    raise CheckpointError(
                        "The last epoch was stopped or failed, so the trainer is between two epochs. Resume from the "
                        "last checkpoint of checkpoint_every, or keep only the weights with save_model."
                    )
                if self._distributed is None and not self._writes_files():
                    return filename
                state = self._checkpoint_state()
                self._on_main(lambda: write_checkpoint(state, filename))
                return filename

            def load_checkpoint(self, filename: Optional[str] = None, strict: bool = True) -> None:
                """
                Restore a checkpoint written by save_checkpoint, using weights-only loading.

                The file is checked before anything changes, and the previous state is put back if
                restoring fails. There is no partial restore. apply_weights(filename) loads only the model.

                Parameters
                ----------
                filename : str, optional
                    Source file. Default is resume.ckpt in save_path.
                strict : bool, optional
                    Require the same lifecycle add-ons as in the file, except loggers, WatchAddon and those without
                    state. If False, add-ons missing on either side are skipped. Everything else must always match.

                .. versionchanged:: 1.1.0
                    Loggers and WatchAddon may differ from those in the file.

                Raises
                ------
                CheckpointError
                    If the file is damaged, has another version or does not fit this trainer.
                """
                self._check_processes()
                if self._run_state is not None:
                    raise CheckpointError("load_checkpoint cannot be called during a run.")
                state = read_checkpoint(os.path.join(self.save_path, "resume.ckpt") if filename is None else filename)
                self._check_compatible(state, strict)
                before = self._checkpoint_state()
                try:
                    self._restore_checkpoint(state, strict)
                except BaseException as e:
                    self._restore_checkpoint(before, strict=True)
                    if not isinstance(e, Exception):
                        raise
                    raise CheckpointError(f"The checkpoint could not be restored: {e}") from e
                self._partial_epoch = False
                # In-memory best weights of earlier training do not belong to the restored best loss.
                self.weight_buffer.clear()

            def _check_compatible(self, state: dict, strict: bool) -> None:
                saved, current = state["meta"], self._checkpoint_meta()
                problems = [
                    f"{name} is {saved.get(name)!r} in the file but {current[name]!r} in the trainer"
                    for name in ("optimizer", "scheduler", "scheduler_step_on_batch", "precision")
                    if saved.get(name) != current[name]
                ]
                if (state["scaler"] is None) != (self._amp_scaler() is None):
                    problems.append("only one of the file and the trainer uses a gradient scaler")
                model, saved_model = model_state(self._unwrapped_model()), plain_names(state["model"])
                missing, unexpected = model.keys() - saved_model.keys(), saved_model.keys() - model.keys()
                if missing or unexpected:
                    problems.append(f"model keys differ, missing {sorted(missing)}, unexpected {sorted(unexpected)}")
                for key in sorted(model.keys() & saved_model.keys()):
                    ours, theirs = model[key], saved_model[key]
                    if isinstance(ours, torch.Tensor) and (ours.shape, ours.dtype) != (
                        getattr(theirs, "shape", None),
                        getattr(theirs, "dtype", None),
                    ):
                        problems.append(f"model entry {key!r} has another shape or dtype")
                try:
                    self._matching_addon_states(state["addons"], strict)
                except ValueError as e:
                    problems.append(str(e))
                if problems:
                    raise CheckpointError("The checkpoint does not fit this trainer:\n- " + "\n- ".join(problems))

            def _restore_checkpoint(self, state: dict, strict: bool) -> None:
                load_model_state(self._unwrapped_model(), state["model"])
                if self.optimizer is not None:
                    self.optimizer.load_state_dict(state["optimizer"])
                if self.scheduler is not None:
                    self.scheduler.load_state_dict(state["scheduler"])
                if self._amp_scaler() is not None:
                    self._amp_scaler().load_state_dict(state["scaler"])
                self.progress_checker.load_state_dict(state["progress"])
                best_loss = float(state["best_loss"])
                self.loss_buffer = best_loss if best_loss == best_loss else torch.inf  # NaN in files of older versions
                self.load_addon_state_dict(state["addons"], strict)
                # Last, because restoring other parts may draw random numbers.
                set_rng_state(state["rng"], self._rng_devices())
                self._other_rng = state["rank_rng"]
                self._other_rng_loaded = True

            def save_model(self, filename: str) -> None:
                with self._whole_state(optimizer=False):
                    self._write_model(filename)

            def _write_model(self, filename: str) -> None:
                if not hasattr(filename, "write") and not self._writes_files():
                    return
                if self.save_format == "safetensor":
                    with atomic_path(filename) as temporary:
                        safetensors.torch.save_file(model_state(self._own_model()), temporary)
                elif hasattr(filename, "write"):
                    torch.save(model_state(self._own_model()), filename)
                else:
                    with atomic_path(filename) as temporary:
                        torch.save(model_state(self._own_model()), temporary)

            def save_optimizer(self) -> None:
                with self._whole_state():
                    if self.optimizer is not None and self._writes_files():
                        with atomic_path(os.path.join(self.save_path, "optimizer.zae")) as temporary:
                            torch.save(self.optimizer.state_dict(), temporary)

            def save_scheduler(self) -> None:
                if self.scheduler is not None and self._writes_files():
                    with atomic_path(os.path.join(self.save_path, "scheduler.zae")) as temporary:
                        torch.save(self.scheduler.state_dict(), temporary)

            def save_result(self) -> None:
                """Do nothing. Subclasses may save results here, and have to call it themselves."""

            def save_state(self) -> None:
                """
                Save the state of the model, optimizer, and scheduler.

                This exports the best model. It is not enough to resume training. See save_checkpoint.
                """
                self.save_model(os.path.join(self.save_path, f"model.{self.save_format}"))
                self.save_optimizer()
                self.save_scheduler()

            def load_state(self, *, allow_legacy_pickle: bool = False) -> None:
                """
                Load model, optimizer, and scheduler state from trusted files.

                New optimizer and scheduler files use torch serialization with
                restricted weights-only loading. Older raw pickle files require
                explicit `allow_legacy_pickle=True`. This must only be used for
                files whose provenance and integrity you trust; pickle may
                execute code. No automatic unsafe fallback is performed.
                """
                if type(allow_legacy_pickle) is not bool:
                    raise TypeError("allow_legacy_pickle must be a boolean")
                model_file = os.path.join(self.save_path, f"model.{self.save_format}")
                optimizer_file = os.path.join(self.save_path, "optimizer.zae")
                scheduler_file = os.path.join(self.save_path, "scheduler.zae")

                def read_auxiliary(filename):
                    # Inspect and read from the same opened handle, not two
                    # successive opens of a potentially replaced path.
                    with open(filename, "rb") as stream:
                        if zipfile.is_zipfile(stream):
                            stream.seek(0)
                            return torch.load(stream, map_location="cpu", weights_only=True)
                        if allow_legacy_pickle is not True:
                            raise ValueError(
                                f"Legacy or invalid state file {filename!r}. "
                                "Only for trusted legacy files, explicitly pass allow_legacy_pickle=True."
                            )
                        stream.seek(0)
                        return pickle.load(stream)

                # Read all present files before mutating model/optimizer/scheduler
                # state. load_checkpoint also rolls back a failed restore.
                weights = optimizer_state = scheduler_state = None
                if self.save_format == "ckpt" and os.path.exists(model_file):
                    weights = torch.load(model_file, map_location="cpu", weights_only=True)
                elif self.save_format == "safetensor" and os.path.exists(model_file):
                    weights = safetensors.torch.load_file(model_file, device="cpu")

                if self.optimizer is not None and os.path.exists(optimizer_file):
                    optimizer_state = read_auxiliary(optimizer_file)
                if self.scheduler is not None and os.path.exists(scheduler_file):
                    scheduler_state = read_auxiliary(scheduler_file)

                if weights is not None:
                    load_model_state(self._own_model(), weights)
                if optimizer_state is not None:
                    self.optimizer.load_state_dict(optimizer_state)
                if scheduler_state is not None:
                    self.scheduler.load_state_dict(scheduler_state)

        return TrainerWithStateManager
