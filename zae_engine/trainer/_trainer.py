import sys
import time
from abc import ABC, abstractmethod
from collections import defaultdict
from contextlib import ExitStack, contextmanager, nullcontext
from copy import deepcopy
from typing import Any, Tuple, Dict, Union, Optional, TypeVar, Type, Sequence

import tqdm
import numpy as np
import torch
from torch import optim
from torch.utils import data as td

from ..schedulers import core
from ._checkpoint import FORMAT as CHECKPOINT_FORMAT
from ._checkpoint import load_model_state, model_state
from ._console import BAR_FORMAT, LINE_INTERVAL, is_live, means, postfix_of, print_above_bars, summarize
from ._lifecycle import AddOnSpec, RunState, _scalars, describe_addon
from ._merger import AddOnMerger
from ._records import LossHistory, OutputStore, PackedLosses, RunningMeans, StepLog
from ._records import is_output, record_loss, without_rest
from ._smoke import SmokeReport, smoke_test

T = TypeVar("T", bound="Trainer")


_RECORDERS = {"zae.mlflow_logger", "zae.wandb_logger", "zae.watch"}  # they do not affect the training


class Trainer(ABC):
    """
    Abstract class for experiments with 2 abstract methods train_step and test_step.
    Note that both the train_step and test_step receive batch and return a dictionary.
    More detail about those are in each method's docstring.

    Parameters
    ----------
    model : torch.nn.Module
        The model to be trained or tested.
    device : Union[str, torch.device, Sequence[torch.device]]
        The device(s) to run the model on (e.g., 'cuda' or [torch.device('cuda:0'), torch.device('cuda:1')]).
        'cuda' without an index is the current CUDA device.
    mode : str
        The mode of the trainer, either 'train' or 'test'.
    optimizer : torch.optim.Optimizer
        The optimizer for training the model.
    scheduler : Optional[Union[torch.optim.lr_scheduler._LRScheduler, core.SchedulerBase]]
        The learning rate scheduler for the optimizer.
    log_bar : bool, optional
        Whether to display a progress bar during training/testing, by default True. Files and pipes get a line every
        30 seconds instead. If False, every batch is printed. In each case, a line with the results of every epoch stays.

        .. versionchanged:: 1.0.0
           The line of an epoch has the mean of every logged number. Before, it had only the results of
           `metric_on_epoch_end`, and there was none in the test mode.
    scheduler_step_on_batch : bool, optional
        Whether to update the scheduler on each batch, by default False.
    gradient_clip : float, optional
        Gradient clipping value. If 0, no gradient clipping is applied, by default 0.0.

    Notes
    -----
    - The `metric_on_epoch_end` method is provided for calculating and logging custom metrics
      at the end of each epoch. It should be overridden by subclasses if custom metrics are needed.
    - The method `metric_on_epoch_end` is expected to return a dictionary where keys are metric
      names and values are the corresponding computed values. These metrics will be displayed in
      the progress bar if `log_bar` is enabled.

    Examples
    --------
    >>> import torch
    >>> from torch import nn
    >>> from zae_engine.trainer import Trainer
    >>> class Regression(Trainer):
    ...     def train_step(self, batch):
    ...         x, y = batch
    ...         return {"loss": nn.functional.mse_loss(self.model(x), y)}
    ...
    ...     def test_step(self, batch):
    ...         return self.train_step(batch)
    ...
    >>> model = nn.Linear(3, 1)
    >>> batches = [(torch.randn(8, 3), torch.randn(8, 1)) for _ in range(4)]
    >>> trainer = Regression(model, "cpu", "train", torch.optim.Adam(model.parameters()))
    >>> trainer.run(n_epoch=2, loader=batches, valid_loader=batches)
    >>> trainer.progress_checker.completed_epochs
    2
    """

    # Class defaults keep subclasses working that do not call every base initializer.
    _installed_addons: Tuple[Tuple[type, AddOnSpec], ...] = ()
    _lifecycle_addons: tuple = ()
    _run_state: Optional[RunState] = None
    _watcher = None  # records the runs for zae watch if the environment asks for it
    _stop_reason: Optional[str] = None
    # Set by MultiGPUAddon while this process trains together with others.
    _distributed = None
    _other_rng: Sequence[dict] = ()  # random states of ranks 1 and up
    _other_rng_loaded = False
    _several_processes = False
    _partial_epoch = False  # the last training epoch was stopped or failed
    _silent = False
    _log_every = 0  # of set_log_every
    _epoch_label = ""
    _validating = False  # a validation pass of a training, which runs in the mode "test"

    def __init__(
        self,
        model,
        device: Union[str, torch.device, Sequence[torch.device]],
        mode: str,
        optimizer: optim.Optimizer,
        scheduler: Optional[Union[optim.lr_scheduler.LRScheduler, core.T]] = None,
        *,
        log_bar: bool = True,
        scheduler_step_on_batch: bool = False,
        gradient_clip: float = 0.0,
    ):
        self.primary_device_index = 0  # Default index is 0, will be adjusted in multi-GPU cases
        # Init with given args (positional params)
        self._set_device(device)
        self.model = self._to_device(model)
        self.mode = mode
        self.optimizer = optimizer
        self.scheduler = scheduler
        # Init with given args (named params)
        self.log_bar = log_bar
        self.scheduler_step_on_batch = scheduler_step_on_batch
        self.gradient_clip = gradient_clip

        self.progress_checker = ProgressChecker()

        # Init vars
        self.log_train, self.log_test = StepLog(), StepLog()
        self.train_metrics, self.test_metrics = {}, {}
        self.loss_history_train, self.loss_history_test = PackedLosses(), PackedLosses()
        self.loss_buffer, self.weight_buffer = torch.inf, defaultdict(list)
        self.loader, self.n_data, self.batch_size = None, None, None
        self.valid_loader, self.n_valid_data, self.valid_batch_size = None, None, None

    loss_history_train, loss_history_test = LossHistory(), LossHistory()

    @classmethod
    def add_on(cls, *add_on_cls: "Type[AddOnBase]") -> Type[T]:
        """
        Install one or more add-ons to the Trainer class.

        Parameters
        ----------
        add_on_cls : Type[AddOnBase]
            One or more add-on classes to install. Declared relationships are checked before anything
            is applied, and may change the order. Without them the given order is used.

        Returns
        -------
        Type[Trainer]
            The modified Trainer class with the add-ons applied.

        Raises
        ------
        AddOnError
            If the add-ons cannot be combined with each other or with those already installed.

        Examples
        --------
        >>> trainer = Trainer.add_on(MultiGPUAddon, SomeOtherAddon)(model, [device1, device2], mode='train', scheduler=scheduler, optimizer=optimizer)
        """
        base_cls, remaining = cls, AddOnMerger(cls).resolve(*add_on_cls)
        while remaining:
            add_on, *remaining = remaining
            applied = add_on.apply(base_cls)
            if not isinstance(applied, type) or not issubclass(applied, base_cls):
                raise TypeError(f"{describe_addon(add_on).id}.apply must return a subclass of the class it was given.")
            entry = (add_on if isinstance(add_on, type) else type(add_on), describe_addon(add_on))
            expected = (*base_cls._installed_addons, entry)
            nested = applied._installed_addons != base_cls._installed_addons
            if applied._installed_addons != expected or applied is base_cls:
                if applied is base_cls or "_installed_addons" in vars(applied):
                    # Do not write this entry onto a class that belongs to someone else.
                    applied = type(applied)(applied.__name__, (applied,), {"__module__": applied.__module__})
                applied._installed_addons = (*applied._installed_addons, entry)
                applied._addon_origin = (base_cls, add_on)  # to build the same class in another process
                if nested:
                    # apply installed further add-ons that the first check could not see.
                    remaining = AddOnMerger(applied).resolve(*remaining)
            base_cls = applied
        return base_cls

    @classmethod
    def addon_specs(cls) -> Tuple[AddOnSpec, ...]:
        """Specs of all installed add-ons in the order they were applied, across chained add_on calls."""
        return tuple(spec for _, spec in cls._installed_addons)

    def _register_addon(self, addon_id: str, addon) -> None:
        if addon_id in dict(self._lifecycle_addons):
            raise ValueError(f"Lifecycle add-on ID {addon_id!r} is used twice. Declare a unique addon_spec.")
        self._lifecycle_addons = (*self._lifecycle_addons, (addon_id, addon))

    def request_stop(self, reason: str = "requested") -> bool:
        """
        Ask the current run to stop before its next nonempty batch.

        This only records the first reason, so it is safe to call from a signal handler.
        An epoch with unprocessed training or validation batches is not committed.

        Parameters
        ----------
        reason : str, optional
            Nonempty reason exposed as TrainingContext.stop_reason.

        Returns
        -------
        bool
            False if no run is active. The request is then ignored.
        """
        if not isinstance(reason, str) or not reason:
            raise ValueError("A stop request needs a nonempty reason.")
        state = self._run_state
        if state is None:
            return False
        state.request_stop(reason)
        return True

    @property
    def stop_reason(self) -> Optional[str]:
        """Why the current run, or the last one if none is active, was asked to stop. None if it was not."""
        return self._stop_reason if self._run_state is None else self._run_state.stop_reason

    def addon_state_dict(self) -> Dict[str, dict]:
        """Collect the state and state version of every lifecycle add-on, keyed by add-on ID."""
        return {
            addon_id: {"version": addon.state_version, "state": addon.state_dict()}
            for addon_id, addon in self._lifecycle_addons
        }

    def load_addon_state_dict(self, states: Dict[str, dict], strict: bool = True) -> None:
        """
        Restore lifecycle add-on state. IDs and versions are checked before any add-on changes.

        Parameters
        ----------
        states : Dict[str, dict]
            Result of addon_state_dict.
        strict : bool, optional
            Require the installed add-on IDs, except for loggers, WatchAddon and add-ons without state. If False, load
            only the IDs in common.
        """
        for _, addon, record in self._matching_addon_states(states, strict):
            addon.load_state_dict(record["state"], record["version"])

    def _matching_addon_states(self, states: Dict[str, dict], strict: bool) -> list:
        """Check add-on states without changing any add-on."""
        addons = dict(self._lifecycle_addons)
        if strict:
            # Add-ons without state, and those that only record a training, may be added or removed freely.
            missing = sorted(i for i in addons.keys() - states.keys() - _RECORDERS if addons[i].state_dict())
            unexpected = sorted(
                i
                for i in states.keys() - addons.keys() - _RECORDERS
                if not isinstance(states[i], dict) or states[i].get("state", 1)
            )
            if missing or unexpected:
                raise ValueError(f"Add-on states do not match. Missing: {missing}, unexpected: {unexpected}.")
        selected = [(addon_id, addon, states[addon_id]) for addon_id, addon in addons.items() if addon_id in states]
        for addon_id, addon, record in selected:
            if not isinstance(record, dict) or record.keys() != {"version", "state"}:
                raise ValueError(f"Invalid state record for add-on {addon_id!r}.")
            version = record["version"]
            if type(version) is not int or not 1 <= version <= addon.state_version:
                raise ValueError(
                    f"State version {version!r} of add-on {addon_id!r} is not supported. "
                    f"Installed version is {addon.state_version}."
                )
        return selected

    def _to_cpu(self, *args) -> Union[Tuple[torch.Tensor, ...], torch.Tensor]:
        """
        Cast given arguments to CPU.

        Parameters
        ----------
        args : Single argument or variable-length sequence of arguments.
            The arguments to be cast to CPU.

        Returns
        -------
        Single argument or variable-length sequence of arguments in CPU.
        """
        if len(args) == 1:
            a = args[0]
            if isinstance(a, torch.Tensor):
                return a.detach().cpu()
            else:
                return a
        else:
            return tuple([self._to_cpu(a) for a in args])

    def _set_device(self, device: Union[str, torch.device, Sequence[torch.device]]):
        if isinstance(device, (list, tuple)):
            # multi GPU
            self.device = device
        else:
            # single GPU
            device = torch.device(device)
            self.device = [device]
            # Without an index, "cuda" means the current device, and set_device would reject it.
            if device.type == "cuda" and device.index is not None:
                torch.cuda.set_device(device)

    def _to_device(
        self, *args, **kwargs
    ) -> Union[Tuple[Union[torch.Tensor, torch.nn.Module]], Union[torch.Tensor, torch.nn.Module]]:
        """
        Cast given arguments to the appropriate device.

        Parameters
        ----------
        args : Single argument or variable-length sequence of arguments.
            The arguments to be cast to the specified device.

        Returns
        -------
        Single argument or variable-length sequence of arguments in device.
        """
        device = self.device[self.primary_device_index]  # Use the primary device index to select the correct device

        def move(value):
            # Listing the attributes takes longer than moving a small tensor.
            return value.to(device) if isinstance(value, torch.Tensor) or "to" in value.__dir__() else value

        if args:
            if len(args) == 1:
                return move(args[0])
            else:
                return tuple([move(a) for a in args])
        elif kwargs:
            return {k: move(v) for k, v in kwargs.items()}

    def _data_count(self, initial=False) -> None:
        """
        Count the number of data in loader.

        Parameters
        ----------
        initial : bool, optional
            Whether to count the initial number of data in the loader, by default False.
        """
        if initial:
            self.n_data = len(getattr(self.loader, "dataset", self.loader)) if self.loader is not None else 0
            self.n_valid_data = (
                len(getattr(self.valid_loader, "dataset", self.valid_loader)) if self.valid_loader is not None else 0
            )
        else:
            if self.mode == "test" and self.valid_loader is not None:
                self.n_valid_data -= self.valid_batch_size
            else:
                self.n_data -= self.batch_size

    def _check_batch_size(self):
        """Check batch size of loader."""
        self.batch_size = getattr(self.loader, "batch_size", 1) or 1
        self.valid_batch_size = 0 if self.valid_loader is None else (getattr(self.valid_loader, "batch_size", 1) or 1)

    def _scheduler_step_check(self, epoch: int) -> None:
        """
        Check if the scheduler's total iterations are sufficient for the given epoch.

        Parameters
        ----------
        epoch : int
            The current epoch number.
        """
        if self.scheduler_step_on_batch and "total_iters" in getattr(self.scheduler, "__dict__", {}):
            need_steps = epoch * len(self.loader)
            assert self.scheduler.total_iters >= need_steps, (
                f'The "total_iters" {self.scheduler.total_iters} for the given scheduler is insufficient.'
                f"It must be at least more than the total iterations {need_steps} required during training."
            )

    def run(self, n_epoch: int, loader: td.DataLoader, valid_loader: Optional[td.DataLoader] = None, **kwargs) -> None:
        """
        Run the training/testing process for a given number of epochs.

        Parameters
        ----------
        n_epoch : int
            The number of epochs to run.
        loader : td.DataLoader
            The data loader for the training/testing data.
        valid_loader : Optional[td.DataLoader], optional
            The data loader for validation data, by default None.
        """
        if self._run_state is not None and self._lifecycle_addons:
            raise RuntimeError("Trainer.run cannot be nested when lifecycle add-ons are installed.")
        outer, self._run_state = self._run_state, RunState(self, self._addons_of_run())
        try:
            with self._run_state.session() as state:
                self._run_epochs(state, n_epoch, loader, valid_loader, **kwargs)
        finally:
            self._stop_reason = self._run_state.stop_reason
            self._run_state = outer

    def _addons_of_run(self) -> tuple:
        """Lifecycle add-ons of a run. Those of zae watch join on request, without becoming part of checkpoints."""
        from .addons.watch import WatchAddon, watch_requested

        if self._run_state is not None or not watch_requested() or "zae.watch" in dict(self._lifecycle_addons):
            return self._lifecycle_addons
        if self._watcher is None:
            self._watcher = WatchAddon()
        return (*self._lifecycle_addons, ("zae.watch", self._watcher))

    def smoke(
        self,
        loader: td.DataLoader,
        valid_loader: Optional[td.DataLoader] = None,
        steps: int = 5,
        valid_steps: int = 2,
        **kwargs,
    ) -> SmokeReport:
        """
        Try a few steps before a long training, and estimate time and memory of a whole epoch from them.

        It runs training, validation and metric_on_epoch_end, prints a summary, and then restores the model, optimizer,
        scheduler, random states and logs. So run trains as if there had been no smoke test.

        Parameters
        ----------
        loader : td.DataLoader
            The data loader that run will receive.
        valid_loader : Optional[td.DataLoader], optional
            The data loader for validation data, by default None.
        steps : int, optional
            Number of training steps to try, by default 5. More steps give better estimates.
        valid_steps : int, optional
            Number of validation steps to try, by default 2.
        kwargs
            Further arguments of run.

        Returns
        -------
        SmokeReport
            The estimates.

        Raises
        ------
        RuntimeError
            If the loss is not finite or the training will run out of memory or disk space. Errors of a step are raised
            as they are. The state is restored in any case.

        Notes
        -----
        - The first step prepares caches and workers, so it does not count for the time.
        - Batches that are larger than those of the first steps need more memory than estimated.
        - Lifecycle add-ons, such as WandBLoggerAddon, do not start. Nothing is logged or saved.
        - Attributes that your steps change inside objects, such as lists, and the state of data sets are not restored.
        - Training on several devices is not supported yet.
        """
        return smoke_test(self, loader, valid_loader, steps, valid_steps, **kwargs)

    def _start_iterator(self, loader):
        """Create the iterator of a loader, and with it the loader workers, as the installed add-ons need them."""
        with ExitStack() as stack:
            for _, addon in self._lifecycle_addons:
                stack.enter_context(addon._starting_workers(loader))
            return iter(loader)

    def _batches(self, loader, state: Optional[RunState]):
        """
        Yield the position and content of nonempty batches until the data ends or the run is stopped.

        After a stop, do not depend on loader workers, which Ctrl+C may have ended as well.
        """
        workers = getattr(loader, "num_workers", 0)
        iterator = self._start_iterator(loader)
        count = 0
        while True:
            stopped = state is not None and state.stop_reason is not None
            if stopped and workers and count < len(loader):
                state.interrupted = True
                return
            try:
                batch = next(iterator)
            except StopIteration:
                return
            except Exception as e:
                if state is None or not self._workers_interrupted(e, loader, state):
                    raise
                state.interrupted = True
                return
            count += 1
            if self._empty_batch(batch):
                continue
            if state is not None and state.stop_reason is not None:
                state.interrupted = True
                return
            yield count, batch

    @staticmethod
    def _workers_interrupted(error: Exception, loader, state: RunState) -> bool:
        """Whether a loader failed only because its workers ended together with a requested stop."""
        message = str(error)
        if not getattr(loader, "num_workers", 0) or message.startswith("Caught "):
            return False  # raised by the dataset, and passed on by a worker
        if not isinstance(error, (OSError, EOFError)) and "DataLoader worker" not in message:
            return False
        if state.stop_reason is None:
            time.sleep(0.1)  # Ctrl+C may reach the workers first
        return state.stop_reason is not None

    def _stop_agreed(self, state: RunState) -> bool:
        """Whether to end the run between two epochs."""
        return state.stop_reason is not None

    def _epoch_metrics(self, state: Optional[RunState]) -> Dict[str, float]:
        """Metrics of a completed pass."""
        return self.metric_on_epoch_end()

    def _writes_files(self) -> bool:
        """Whether this process writes files. Only one of several processes does."""
        return True

    def _own_model(self) -> torch.nn.Module:
        """The model as given by the user, without a wrapper added for distributed training."""
        return self.model

    def _whole_state(self, optimizer: bool = True):
        """
        Context in which the model, and the optimizer if requested, are complete on this process.

        If the model is divided between processes, all of them have to enter it. It may be nested.
        """
        return nullcontext()

    def _run_epochs(self, state: RunState, n_epoch, loader, valid_loader, /, **kwargs) -> None:
        self.loader, self.valid_loader = loader, valid_loader
        self._check_batch_size()
        if self.mode == "train" and self.scheduler is not None:
            self._scheduler_step_check(n_epoch)
        start = self.progress_checker.completed_epochs
        state.epochs = start + n_epoch
        stream = sys.stderr
        live = self.log_bar and is_live(stream)
        with (
            self._preserve_mode(on_error_only=True),
            print_above_bars(live),
            tqdm.tqdm(
                range(start, start + n_epoch),
                dynamic_ncols=True,
                miniters=1,  # otherwise, a thread of tqdm redraws the bar while the user answers a prompt
                file=stream,
                leave=False,
                disable=not live,
            ) as progress,
        ):
            for _ in progress:
                if self._stop_agreed(state):
                    break
                epoch = self.progress_checker.completed_epochs
                self._epoch_label = f"Epoch {epoch + 1}/{start + n_epoch}" if self.mode == "train" else "Test"
                progress.set_description(self._epoch_label)
                if not self.log_bar and not self._silent:
                    print(self._epoch_label)
                self._data_count(initial=True)
                before = self.progress_checker.get_step()
                state.interrupted = False
                partial = self._partial_epoch
                self._partial_epoch = partial or self.mode == "train"
                state.dispatch("on_epoch_start")
                self.run_epoch(loader, **kwargs)
                if state.interrupted:
                    break
                if self.mode != "train":
                    results = summarize({**means(self.log_test), **self.test_metrics}, "test_")
                    if results and not self._silent:
                        progress.write(f"{self._epoch_label} | {results}", file=stream)
                    continue

                # Legacy run_batch overrides may only update the one-based checker or log loss.
                losses = self.log_train.get("loss", [])
                if self.progress_checker.get_step() == before and not losses:
                    self._partial_epoch = partial  # nothing changed, but an earlier epoch may be unfinished
                    continue
                results = [summarize({**means(self.log_train), **self.train_metrics}, "train_")]
                if valid_loader is not None:
                    with self._preserve_mode():
                        self.toggle("test")
                        self._validating = True
                        try:
                            self.run_epoch(valid_loader, **kwargs)
                        finally:
                            self._validating = False
                        losses = self.log_test.get("loss") or losses
                    if state.interrupted:
                        break
                    results.append(summarize({**means(self.log_test), **self.test_metrics}, "valid_"))

                if not self._silent:
                    progress.write(" | ".join([self._epoch_label, *filter(None, results)]), file=stream)
                loss = np.mean(losses).item() if losses else None
                # Epoch policies follow completed passes even when all updates were skipped.
                if not self.scheduler_step_on_batch:
                    self._step_scheduler(loss, **kwargs)
                self.progress_checker.update_epoch()
                self._partial_epoch = False
                if loss is not None:
                    self.check_better(cur_epoch=self.progress_checker.completed_epochs - 1, cur_loss=loss)
                state.dispatch(
                    "on_epoch_commit",
                    lambda: {
                        **_scalars(self.train_metrics, "train_"),
                        **_scalars(self.test_metrics, "test_"),
                        **_scalars({"loss": loss}),
                    },
                )
                self._epoch_committed()
        # The last hooks may have requested a stop, which has to reach on_stop on every process.
        self._stop_agreed(state)

    def _epoch_committed(self) -> None:
        """Called after every on_epoch_commit hook, when the state of all add-ons belongs to this epoch."""

    @contextmanager
    def _preserve_mode(self, *, on_error_only=False):
        """Restore the caller's trainer and model modes, including exceptional exits."""
        mode, training = self.mode, self.model.training
        restore = True
        try:
            yield
            restore = not on_error_only
        finally:
            if restore:
                if self.mode != mode:
                    self.toggle(mode)
                if self.model.training != training:
                    self.model.train(training)

    @staticmethod
    def _empty_batch(batch):
        """Skip only unambiguous empty batches. Override for task-specific batch axes."""
        if batch is None or (isinstance(batch, (dict, tuple, list)) and not batch):
            return True

        def leading_sizes(value):
            if isinstance(value, torch.Tensor):
                if value.ndim:
                    yield value.size(0)
            elif isinstance(value, (dict, tuple, list)):
                for child in value.values() if isinstance(value, dict) else value:
                    yield from leading_sizes(child)

        # Scalars and metadata have no batch axis. A nonempty tensor may have empty annotations.
        found_tensor = False
        for size in leading_sizes(batch):
            if size:
                return False
            found_tensor = True
        return found_tensor

    def run_epoch(self, loader: td.DataLoader, **kwargs) -> None:
        """Process one pass. Only run() commits training epochs and drives lifecycle add-ons."""
        state = self._run_state
        if state is not None and state.paused:
            state = None
        live = self.log_bar and is_live(sys.stderr)
        every = 0 if self._validating else self._log_every
        printed = time.monotonic()
        with (
            self._preserve_mode(on_error_only=True),
            tqdm.tqdm(
                total=len(loader),
                desc=self._pass_name(),
                bar_format=BAR_FORMAT,
                position=1,
                leave=False,
                miniters=1,
                dynamic_ncols=True,
                file=sys.stderr,
                disable=not live,
            ) as progress,
        ):
            self.log_reset()
            done, since = 0, {}
            for i, batch in self._batches(loader, state):
                if state is not None:
                    state.batch, state.batches = i, len(loader)
                    logged = {k: len(v) for k, v in self._current_log().items()} if state.started else {}
                self._output_store().position = i, len(loader)
                self.run_batch(batch, **kwargs)
                self._data_count(self.batch_size is None)
                desc = self.print_log(cur_batch=i, num_batch=len(loader))
                if live:
                    # update decides when to draw, so that short batches do not wait for the terminal.
                    progress.set_postfix(postfix_of(desc, f"{i}/{len(loader)}"), refresh=False)
                    progress.update(i - done)
                    done = i
                elif every:
                    pass
                elif self.log_bar:
                    if time.monotonic() - printed >= LINE_INTERVAL:
                        printed = time.monotonic()
                        self._print_batch(desc, i, len(loader))
                elif not self._silent:
                    print(desc)
                if every and i % every == 0:
                    if not self._silent:
                        self._print_means(since, i, len(loader), progress if live else None)
                    since = {k: len(v) for k, v in self._current_log().items()}
                if state is not None:
                    state.dispatch("on_batch_end", lambda: self._new_scalars(logged))
            if state is not None and state.interrupted:
                return
            target_metrics = self.train_metrics if self.mode == "train" else self.test_metrics
            target_metrics.update(self._epoch_metrics(state))

    def set_log_every(self, batches: int) -> None:
        """
        Write a line with the means of every given number of batches, in addition to the line of each epoch.

        Call it before run.

        Parameters
        ----------
        batches : int
            Number of batches of a line. 0 turns the lines off, which is the default.

        Notes
        -----
        - The lines stay above the progress bar. They replace the line of every 30 seconds in files, and the line of
          every batch if `log_bar` is False.
        - Validation within a training gets no such lines.

        .. versionadded:: 1.1.0

        Examples
        --------
        >>> trainer.set_log_every(100)
        >>> trainer.run(10, loader, valid_loader)
        Epoch 1/10 train 100/938 | loss: 0.8312, LR: 1.000e-03
        """
        if type(batches) is not int or batches < 0:
            raise ValueError(f"The number of batches must be a nonnegative integer, got {batches!r}.")
        self._log_every = batches

    def _pass_name(self) -> str:
        """Name of the current pass for the display. Only the separate test mode is called a test."""
        return "valid" if self._validating and self.mode == "test" else self.mode

    def _print_batch(self, description, batch: int, count: int) -> None:
        """Report the progress within an epoch where no bar can be shown."""
        values = postfix_of(description, f"{batch}/{count}")
        if isinstance(values, dict):
            values = ", ".join(f"{k}: {v}" for k, v in values.items())
        self._print_progress(values, batch, count)

    def _print_means(self, since: Dict[str, int], batch: int, count: int, bar=None) -> None:
        """Report the means of everything logged after the given list lengths."""
        values = summarize(means({k: v[since.get(k, 0) :] for k, v in self._current_log().items()}), "")
        if self.mode == "train" and self.optimizer:
            values = ", ".join(filter(None, (values, f"LR: {self.optimizer.param_groups[0]['lr']:.3e}")))
        self._print_progress(values, batch, count, bar)

    def _print_progress(self, values: Any, batch: int, count: int, bar=None) -> None:
        label = " ".join(filter(None, (self._epoch_label, self._pass_name())))
        line = f"{label} {batch}/{count} | {values}"
        if bar is None:
            print(line, file=sys.stderr, flush=True)
        else:
            bar.write(line, file=sys.stderr)

    def _current_log(self) -> dict:
        return self.log_train if self.mode == "train" else self.log_test

    def _new_scalars(self, logged: Dict[str, int]) -> Dict[str, float]:
        """Scalars logged since the given list lengths were taken."""
        return _scalars({k: v[-1] for k, v in self._current_log().items() if len(v) > logged.get(k, 0)})

    def _transfer_batch(self, batch):
        if isinstance(batch, dict):
            return self._to_device(**batch)
        if isinstance(batch, torch.Tensor):
            return self._to_device(batch)
        return self._to_device(*batch)

    def _forward_loss(self, batch):
        return self.train_step(batch) if self.mode == "train" else self.test_step(batch)

    def _backward(self, loss):
        loss.backward()

    def _clip_gradients(self):
        if self.gradient_clip:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.gradient_clip)

    def _optimizer_step(self) -> bool:
        """Return False explicitly when a policy skips the update."""
        return self._apply_update() is not False

    def _apply_update(self):
        """Call optimizer.step. Precision policies replace this, and leave _optimizer_step to users."""
        return self.optimizer.step()

    def _step_scheduler(self, loss, /, **kwargs):
        """Preserve custom step kwargs. Plateau defaults to the current loss."""
        if self.scheduler is None:
            return
        if isinstance(self.scheduler, optim.lr_scheduler.ReduceLROnPlateau) and "metrics" not in kwargs:
            if loss is None:
                raise ValueError("ReduceLROnPlateau requires a loss or explicit metrics.")
            kwargs["metrics"] = float(loss.detach()) if isinstance(loss, torch.Tensor) else loss
        self.scheduler.step(**kwargs)

    def run_batch(self, batch: Union[tuple, dict], **kwargs) -> None:
        """Run one nonempty batch, recording successful updates before scheduling."""
        if self._empty_batch(batch):
            return
        if self.mode not in ("train", "test"):
            raise ValueError(f"Unexpected mode {self.mode}.")
        with self._preserve_mode(on_error_only=True):
            self._execute_batch(self._transfer_batch(batch), **kwargs)

    def _execute_batch(self, batch, /, **kwargs):
        if self.mode == "train":
            self.model.train()
            self.optimizer.zero_grad()
            step_dict = self._forward_loss(batch)
            self._backward(step_dict["loss"])
            self._clip_gradients()
            if self._optimizer_step():
                self.progress_checker.optimizer_updates += 1
                if self.scheduler_step_on_batch:
                    self._step_scheduler(step_dict["loss"], **kwargs)
        else:
            self.model.eval()
            with torch.no_grad():
                step_dict = self._forward_loss(batch)
        self.logging(step_dict)
        self.progress_checker.update_step()

    @abstractmethod
    def train_step(self, batch: Union[tuple, dict]) -> Dict[str, torch.Tensor]:
        """
        Perform a training step.

        This method must be implemented by subclasses.
        This unused dummy function exists to provide I/O format information.

        The batch is a part of the dataset in the dataloader fetched via the `__getitem__` method.
        The dictionary consists of {'str': torch.tensor(value)}, and must include 'loss'.
        Note that this function works only in 'train' mode, hence the `backward()` method in `nn.Module` is necessary.

        Parameters
        ----------
        batch : Union[tuple, dict]
            A batch of data.

        Returns
        -------
        Dict[str, torch.Tensor]
            A dictionary containing the results of the training step, including the loss.

        Examples
        --------
        >>> x, y, fn = batch['x'], batch['y'], batch['fn']  # or x, y, fn = batch
        >>> outputs = self.model(x)
        >>> loss = criteria(outputs)
        >>> return {"loss": loss, "mean_output": torch.mean(outputs)}
        """

        raise NotImplementedError("train_step must be implemented by subclasses")

    @abstractmethod
    def test_step(self, batch: Union[tuple, dict]) -> Dict[str, torch.Tensor]:
        """
        Perform a testing step.

        This method must be implemented by subclasses.
        This unused dummy function exists to provide I/O format information.

        The batch is a part of the dataset in the dataloader fetched via the `__getitem__` method.
        The dictionary consists of {'str': torch.tensor(value)}, and must include 'loss'.
        Note that this function works only in 'test' mode, and the `backward()` method is not necessary.

        Parameters
        ----------
        batch : Union[tuple, dict]
            A batch of data.

        Returns
        -------
        Dict[str, torch.Tensor]
            A dictionary containing the results of the testing step, including the loss.

        Examples
        --------
        >>> x, y, fn = batch['x'], batch['y'], batch['fn']  # or x, y, fn = batch
        >>> outputs = self.model(x)
        >>> loss = criteria(outputs)
        >>> return {"loss": loss, "mean_output": torch.mean(outputs)}
        """

        raise NotImplementedError("test_step must be implemented by subclasses")

    def metric_on_epoch_end(self) -> Dict[str, float]:
        """
        A method that can be overridden by users to calculate custom metrics at the end of an epoch.

        This method is designed to be flexible and user-extendable. By default, it does nothing
        and returns an empty dictionary. Subclasses can override this method to compute any custom metrics
        based on the results of the epoch.

        Returns
        -------
        Optional[Dict[str, float]]:
            A dictionary containing computed metric values as key-value pairs. The keys represent
            metric names, and the values are their corresponding values. Empty by default.

        Notes
        -----
        - This method is called automatically at the end of each epoch.
        - The results are part of the line that is printed for each epoch. They replace the mean of a logged value with
          the same name.
        - Inside run, outputs of the steps are kept in log_train and log_test only if this method is overridden. Many of
          them move to temporary files. Joining all outputs loads them into main memory again, so return small values
          from the steps where that is enough, such as a confusion matrix per batch.

        Examples
        --------
        To compute a validation accuracy metric:

        >>> class CustomTrainer(Trainer):
        >>>     def metric_on_epoch_end(self) -> Dict[str, float]:
        >>>         if self.mode == "train":
        >>>             return {}
        >>>         # Assume 'output' and 'label' keys exist in log_test
        >>>         outputs = torch.cat(self.log_test["output"], dim=0)  # Combine outputs from all batches
        >>>         labels = torch.cat(self.log_test["label"], dim=0)    # Combine labels from all batches
        >>>         accuracy = (outputs.argmax(dim=1) == labels).float().mean().item()
        >>>         return {"val_accuracy": accuracy}
        """
        return {}

    def logging(self, step_dict: Dict[str, torch.Tensor]) -> None:
        """
        Log the results of a step.

        Parameters
        ----------
        step_dict : Dict[str, torch.Tensor]
            A dictionary containing the results of a training or testing step.
        """
        if step_dict and self.mode not in ("train", "test"):
            raise ValueError(f"Unexpected mode {self.mode}.")
        log = self._current_log()
        kept = {}
        for k, v in step_dict.items():
            # Losses are needed for the scheduler and the best weights, in any shape.
            if k != "loss" and isinstance(log, StepLog) and not self._uses_outputs():
                if is_output(v) or k in log.dropped:
                    log.drop(k, None if "output" in k else self._to_cpu(v))
                    continue
            kept[k] = self._to_cpu(v)
        for k, v_ in zip(kept, without_rest(kept.values())):
            log[k].append(v_)
            if self._output_store().add((self.mode, k), log[k]):
                self._running_means().moved(log.values())
            if self.mode == "train":
                if k == "loss" and v_ is not None:
                    record_loss(self, "loss_history_train", v_)
            else:
                if k == "loss" and v_ is not None:
                    record_loss(self, "loss_history_test", v_)

    def _uses_outputs(self) -> bool:
        """
        Whether anything may read the outputs of a pass when it ends.

        Inside run, that is metric_on_epoch_end or an add-on of the user. Otherwise, the caller reads them.
        """
        state = self._run_state
        if state is None or state.paused:
            return True
        metric = self.metric_on_epoch_end
        if getattr(metric, "__func__", metric) is not Trainer.metric_on_epoch_end:
            return True
        return any(type(a).__module__.split(".")[0] not in ("zae_engine", "zae_cli") for _, a in self._lifecycle_addons)

    def toggle(self, mode: str = None) -> None:
        """
        Switch the mode of the trainer.

        Parameters
        ----------
        mode : str, optional
            The mode to switch to, by default None.
            If None, toggles between 'train' and 'test'.
        """
        if mode:
            self.mode = mode
        else:
            self.mode = "test" if self.mode == "train" else "train"

    def check_better(self, cur_epoch: int, cur_loss: float) -> bool:
        """
        Compare the current model and the in-buffer model to determine if the current model is better.
        The criterion is loss. A CPU copy of the best weights replaces the previous one in weight_buffer["weight"].

        Parameters
        ----------
        cur_epoch : int
            The current epoch number.
        cur_loss : float
            The current loss value.
        """
        if not cur_loss < self.loss_buffer:  # NaN is never better
            return False
        self.weight_buffer["epoch"].append(cur_epoch)
        with self._whole_state(optimizer=False):
            weights = self._own_model().state_dict()
            for key, value in weights.items():
                # state_dict refers to live parameters, which later updates would overwrite.
                tensor = isinstance(value, torch.Tensor)
                weights[key] = value.detach().to("cpu", copy=True) if tensor else deepcopy(value)
        self.weight_buffer["weight"] = [weights]
        self.loss_buffer = cur_loss
        return True

    def log_reset(self, epoch_end: bool = False) -> None:
        """
        Clear the log.
        """
        self.log_train.clear()
        self.log_test.clear()
        self._running_means().clear()
        self._output_store().reset()
        if epoch_end:
            self.train_metrics.clear()
            self.test_metrics.clear()

    def get_loss_history(self, mode: str = "train") -> list:
        """
        Retrieve the list of all step losses.

        Parameters
        ----------
        mode : str, optional
            The mode to retrieve losses for, either 'train' or 'test'. Default is 'train'.

        Returns
        -------
        list
            A list of loss values for each step.
        """
        if mode == "train":
            return self.loss_history_train
        elif mode == "test":
            return self.loss_history_test
        else:
            raise ValueError(f"Mode must be 'train' or 'test', got '{mode}'.")

    def _running_means(self) -> RunningMeans:
        return self.__dict__.setdefault("_shown_means", RunningMeans())

    def _output_store(self) -> OutputStore:
        return self.__dict__.setdefault("_outputs", OutputStore())

    def print_log(self, cur_batch: int, num_batch: int) -> dict:
        """
        Generate the log dictionary for the current batch.

        Parameters
        ----------
        cur_batch : int
            The current batch number.
        num_batch : int
            The total number of batches.

        Returns
        -------
        dict
            A dictionary containing log information for the current batch.
        """
        log = self.log_train if self.mode == "train" else self.log_test
        LR = self.optimizer.param_groups[0]["lr"] if self.optimizer else 0

        # Base log dictionary
        log_dict = {"Batch": f"{cur_batch}/{num_batch}", "LR": f"{LR:.3e}"}
        for k, v in log.items():
            if "output" not in k:  # Include only numerical entries
                log_dict[k] = f"{self._running_means()((self.mode, k), v):.6f}"
        for k, total in getattr(log, "dropped", {}).items():
            if total is not None and total[1]:
                log_dict[k] = f"{total[0] / total[1]:.6f}"

        return log_dict

    def save_model(self, filename: str) -> None:
        """
        Save the model's state dictionary to a file. The names are those of the model without torch.compile.

        Parameters
        ----------
        filename : str
            The name of the file to save the model's state dictionary.
        """
        with self._whole_state(optimizer=False):
            if hasattr(filename, "write") or self._writes_files():
                torch.save(model_state(self._own_model()), filename)

    def apply_weights(self, filename: str = None, strict: bool = True) -> None:
        """
        Update model's weights.
        If filename is None, the model is updated with the best weights of this instance, kept in memory.
        If not, the model is updated with weights loaded from the filename.
        Only load checkpoints from trusted sources. File loading uses the
        restricted weights-only unpickler on a patched PyTorch release.

        Parameters
        ----------
        filename : str, optional
            The name of the file to load the weights from, by default None. This is a file of model weights, or a
            checkpoint written by save_checkpoint, from which only the model is used.
        strict : bool, optional
            Whether to strictly enforce that the keys in `state_dict` match the keys returned by `model.state_dict()`, by default True.
        """
        try:
            if filename:
                weights = torch.load(filename, map_location=torch.device("cpu"), weights_only=True)
                if isinstance(weights, dict) and weights.get("format") == CHECKPOINT_FORMAT:
                    weights = weights["model"]
            else:
                weights = self.weight_buffer["weight"][-1]
            load_model_state(self._own_model(), weights, strict=strict)
        except FileNotFoundError as e:
            print(f"Cannot find file {filename}", e)
        except IndexError as e:
            print(f"There is no weight in buffer of trainer.", e)

    def inference(self, loader: td.DataLoader) -> list:
        """
        Run inference, restoring trainer and model modes even when a step fails.

        Parameters
        ----------
        loader : td.DataLoader
            The data loader for inference.

        Returns
        -------
        list
            The inference results.
        """
        state = self._run_state
        # A lifecycle hook may run inference mid-epoch. Keep the logs and metrics of that epoch.
        kept = (self.log_train, self.log_test, self.test_metrics) if state is not None and state.paused else ()
        copies = [(dict(values), dict(getattr(values, "dropped", {}))) for values in kept]
        store = self.__dict__.pop("_outputs", None) if kept else None
        with self._preserve_mode(), state.pause() if state is not None else nullcontext():
            self.toggle("test")
            try:
                self.run_epoch(loader)
                return self.log_test.get("output", [])
            finally:
                for values, (copy, dropped) in zip(kept, copies):
                    values.clear()
                    values.update(copy)
                    if dropped:
                        values.dropped.update(dropped)
                if store is not None:
                    self._outputs = store


class ProgressChecker:
    """
    A helper class to track the progress of training/testing.

    Attributes
    ----------
    __step : int
        The current step count.
    __epoch : int
        The current epoch count.

    Examples
    --------
    A trainer has one as ``trainer.progress_checker``.

    >>> from zae_engine.trainer import ProgressChecker
    >>> progress = ProgressChecker()
    >>> progress.update_step()
    >>> progress.update_step()
    >>> progress.update_epoch()
    >>> progress.consumed_batches, progress.completed_epochs
    (2, 1)
    >>> progress.get_step(), progress.get_epoch()  # the current ones, counted from 1
    (3, 2)
    """

    def __init__(self):
        self.__step = 1
        self.__epoch = 1
        self.optimizer_updates = 0

    @property
    def completed_epochs(self) -> int:
        """Training epochs committed by run(), excluding validation."""
        return self.__epoch - 1

    @property
    def consumed_batches(self) -> int:
        """Successfully logged batches across training, validation and inference."""
        return self.__step - 1

    def update_step(self):
        """Update the step count."""
        self.__step += 1

    def update_epoch(self):
        """Update the epoch count."""
        self.__epoch += 1

    def set_epoch(self, epoch: int) -> None:
        """Restore the one-based epoch without changing the step count."""
        if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 1:
            raise ValueError("Epoch must be a positive integer.")
        self.__epoch = epoch

    def get_step(self):
        """
        Get the current step count.

        Returns
        -------
        int
            The current step count.
        """
        return self.__step

    def get_epoch(self):
        """
        Get the current epoch count.

        Returns
        -------
        int
            The current epoch count.
        """
        return self.__epoch

    def state_dict(self) -> Dict[str, int]:
        """Return the three core counters."""
        return {name: getattr(self, name) for name in ("completed_epochs", "consumed_batches", "optimizer_updates")}

    def load_state_dict(self, state: Dict[str, int]) -> None:
        """Restore the result of state_dict."""
        if not isinstance(state, dict) or state.keys() != self.state_dict().keys():
            raise ValueError("Progress state must contain exactly the three core counters.")
        if any(type(value) is not int or value < 0 for value in state.values()):
            raise ValueError("Progress counters must be nonnegative integers.")
        self.__epoch = state["completed_epochs"] + 1
        self.__step = state["consumed_batches"] + 1
        self.optimizer_updates = state["optimizer_updates"]

    def init_state(self):
        """Initialize the state by resetting step and epoch counts to 1."""
        self.__step = 1
        self.__epoch = 1
        self.optimizer_updates = 0
