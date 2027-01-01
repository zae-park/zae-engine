"""Try a few steps before a long training, without leaving a trace."""

import copy
import os
import shutil
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import torch

from ._checkpoint import rng_state, set_rng_state
from ._lifecycle import RunState
from ._records import OutputStore, PackedLosses, RunningMeans, StepLog, size_of, temporary_directory

_NUMBER = 700  # bytes of a list entry with a tensor of one value


def _bytes(size: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1000 or unit == "GB":
            return f"{size:.0f} {unit}" if unit == "B" or size >= 100 else f"{size:.1f} {unit}"
        size /= 1024


def _duration(seconds: float) -> str:
    if seconds < 1:
        return f"{seconds * 1000:.0f} ms"
    if seconds < 60:
        return f"{seconds:.1f} s"
    minutes, seconds = divmod(round(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours} h {minutes} min" if hours else f"{minutes} min {seconds} s"


@dataclass(frozen=True)
class SmokeReport:
    """
    Result of Trainer.smoke. Sizes are in bytes, and times in seconds.

    Attributes
    ----------
    steps, valid_steps : int
        Number of steps in a whole epoch.
    step_seconds, valid_step_seconds : float
        Time of one step, including the time to load its batch.
    epoch_seconds : float
        Estimated time of an epoch.
    gpu_peak, gpu_limit : int
        Highest GPU memory, and what this process can get. Both are 0 without CUDA.
    memory, memory_free : int
        Main memory that the trainer itself will need in addition, and the free one.
    disk, disk_free : int
        Temporary disk space for outputs, and the free one.
    kept : dict
        Outputs that are kept until the end of an epoch, with their estimated sizes.
    problems : tuple of str
        Why the training would fail. Empty if it can start.

    Examples
    --------
    >>> import contextlib
    >>> import torch
    >>> from zae_engine.trainer import Trainer
    >>> class Regression(Trainer):
    ...     def train_step(self, batch):
    ...         return {"loss": self.model(batch).square().mean()}
    ...
    ...     def test_step(self, batch):
    ...         return self.train_step(batch)
    ...
    >>> model = torch.nn.Linear(3, 1)
    >>> trainer = Regression(model, "cpu", "train", torch.optim.Adam(model.parameters()))
    >>> batches = [torch.randn(8, 3) for _ in range(40)]
    >>> with contextlib.redirect_stdout(None):  # it also prints a summary
    ...     report = trainer.smoke(batches)
    ...
    >>> report.steps, report.problems
    (40, ())
    >>> trainer.run(2, batches)
    """

    steps: int
    valid_steps: int
    step_seconds: float
    valid_step_seconds: float
    gpu_peak: int = 0
    gpu_limit: int = 0
    memory: int = 0
    memory_free: int = 0
    disk: int = 0
    disk_free: int = 0
    kept: Dict[str, int] = field(default_factory=dict)
    problems: Tuple[str, ...] = ()
    _names: Tuple[str, str] = field(default=("Training", "Validation"), repr=False)

    @property
    def epoch_seconds(self) -> float:
        return self.steps * self.step_seconds + self.valid_steps * self.valid_step_seconds

    def __str__(self) -> str:
        rows = []
        passes = ((self.steps, self.step_seconds), (self.valid_steps, self.valid_step_seconds))
        for name, (steps, seconds) in zip(self._names, passes):
            if steps:
                each = f"{seconds:.2f} s" if seconds >= 0.1 else f"{seconds * 1000:.1f} ms"
                rows.append((name, f"{steps:,} steps x {each} = {_duration(steps * seconds)}"))
        rows.append(("One epoch", f"about {_duration(self.epoch_seconds)}"))
        if self.gpu_limit:
            rows.append(("GPU memory", f"{_bytes(self.gpu_peak)} of {_bytes(self.gpu_limit)}"))
        rows.append(("Main memory", f"{_bytes(self.memory)} more, {_bytes(self.memory_free)} free"))
        if self.disk:
            rows.append(("Disk", f"{_bytes(self.disk)} for outputs, {_bytes(self.disk_free)} free"))
        for name, size in self.kept.items():
            rows.append(("Kept", f"{name}, {_bytes(size)} until the end of an epoch"))
        rows.append(("Result", "ready to train" if not self.problems else "not ready"))
        lines = ["Smoke test", *(f"  {name:<13}{text}" for name, text in rows)]
        return "\n".join([*lines, *(f"  - {problem}" for problem in self.problems)])


def available_memory() -> int:
    """Main memory that this process can still get. Containers may allow less than the computer has."""
    import psutil

    free = [psutil.virtual_memory().available]
    for limit, usage, stat in (
        ("memory.max", "memory.current", "memory.stat"),
        ("memory/memory.limit_in_bytes", "memory/memory.usage_in_bytes", "memory/memory.stat"),
    ):
        try:
            total, used = (int(open(f"/sys/fs/cgroup/{name}").read()) for name in (limit, usage))
            counts = dict(line.split()[:2] for line in open(f"/sys/fs/cgroup/{stat}"))
        except (OSError, ValueError):
            continue  # "max" means that there is no limit
        cached = int(counts.get("total_inactive_file", counts.get("inactive_file", 0)))
        free.append(max(0, total - used + cached))
    return min(free)


class _FirstSteps:
    """The beginning of a loader. It measures the time and the GPU memory after each step."""

    def __init__(self, loader, steps: int, device: Optional[torch.device]):
        if hasattr(loader, "__next__"):
            raise ValueError("smoke would use up the batches of an iterator. Give it a DataLoader or a list.")
        if hasattr(loader, "_iterator"):
            # Running workers would continue with other random numbers than without the smoke test.
            loader = copy.copy(loader)
            loader._iterator = None
            object.__setattr__(loader, "persistent_workers", False)
        self._loader, self._device = loader, device
        self._steps = min(steps, len(loader))
        self._marks, self._allocated = [], []

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self._loader, name)

    def __len__(self):
        return self._steps

    def __iter__(self):
        self._marks.append(time.perf_counter())
        iterator = iter(self._loader)
        for _ in range(self._steps):
            try:
                batch = next(iterator)
            except StopIteration:
                return
            yield batch
            if self._device is not None:
                torch.cuda.synchronize(self._device)
                self._allocated.append(torch.cuda.memory_allocated(self._device))
            self._marks.append(time.perf_counter())

    def seconds(self) -> float:
        marks = self._marks if len(self._marks) < 3 else self._marks[1:]  # the first step prepares caches
        return (marks[-1] - marks[0]) / max(1, len(marks) - 1)

    def growth(self) -> int:
        """GPU memory that every step adds."""
        values = self._allocated[1:]
        steps = [after - before for before, after in zip(values, values[1:])]
        return min(steps) if len(steps) > 1 and min(steps) > 0 else 0


def _generators(loaders) -> list:
    found = {}
    for loader in loaders:
        for owner in (loader, getattr(loader, "sampler", None), getattr(loader, "batch_sampler", None)):
            generator = getattr(owner, "generator", None)
            if isinstance(generator, torch.Generator):
                found[id(generator)] = generator
    return list(found.values())


def _copied(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.detach().to("cpu", copy=True)


@contextmanager
def _model_unchanged(model: torch.nn.Module):
    """Restore parameters, buffers, gradients and modes in place."""
    tensors, slots, modes = {}, [], []
    for module in model.modules():
        modes.append((module, module.training))
        for store in (module._parameters, module._buffers):
            for name, tensor in store.items():
                slots.append((store, name, tensor))
                if tensor is not None and id(tensor) not in tensors:
                    if torch.nn.parameter.is_lazy(tensor):
                        raise ValueError("smoke needs a model whose lazy layers know their size. Run a batch first.")
                    tensors[id(tensor)] = tensor, _copied(tensor), tensor.grad if tensor.is_leaf else None
    for tensor, _, grad in tensors.values():
        if grad is not None:
            tensor.grad = None
    try:
        yield
    finally:
        with torch.no_grad():
            for store, name, tensor in slots:
                store[name] = tensor
            for tensor, value, grad in tensors.values():
                tensor.copy_(value)
                if tensor.is_leaf:
                    tensor.grad = grad
        for module, training in modes:
            module.training = training


@contextmanager
def _optimizer_unchanged(optimizer):
    def save(value):
        return _copied(value) if isinstance(value, torch.Tensor) else copy.deepcopy(value)

    def restore(current, saved):
        if isinstance(current, torch.Tensor) and isinstance(saved, torch.Tensor):
            with torch.no_grad():
                return current.copy_(saved)
        return saved

    groups = [
        (group, {k: (v, save(v)) for k, v in group.items() if k != "params"})
        for group in getattr(optimizer, "param_groups", ())
    ]
    state = getattr(optimizer, "state", {})
    states = {
        key: {k: (v, save(v)) for k, v in value.items()} if isinstance(value, dict) else save(value)
        for key, value in state.items()
    }
    try:
        yield
    finally:
        for group, saved in groups:
            for name in group.keys() - saved.keys() - {"params"}:
                del group[name]
            group.update({k: restore(*values) for k, values in saved.items()})
        state.clear()
        for key, value in states.items():
            state[key] = {k: restore(*v) for k, v in value.items()} if isinstance(value, dict) else value


@contextmanager
def _unchanged(trainer, loaders):
    """Restore everything that training changes, also after an error."""
    devices = [torch.device(device) for device in trainer.device]
    random_state = rng_state(devices)
    generators = [(generator, generator.get_state()) for generator in _generators(loaders)]
    scheduler = trainer.scheduler
    schedule = copy.deepcopy(scheduler.state_dict()) if hasattr(scheduler, "state_dict") else None
    with _model_unchanged(trainer.model), _optimizer_unchanged(trainer.optimizer):
        attributes = dict(trainer.__dict__)
        try:
            trainer.log_train, trainer.log_test = StepLog(), StepLog()
            trainer.train_metrics, trainer.test_metrics = dict(trainer.train_metrics), dict(trainer.test_metrics)
            trainer.loss_history_train, trainer.loss_history_test = PackedLosses(), PackedLosses()
            trainer.progress_checker = copy.deepcopy(trainer.progress_checker)
            trainer._shown_means, trainer._outputs = RunningMeans(), OutputStore()
            if isinstance(getattr(trainer, "scaler", None), torch.amp.GradScaler):
                trainer.scaler = copy.deepcopy(trainer.scaler)
            trainer.log_bar, trainer._silent = False, True
            trainer._run_state = RunState(trainer, ())
            yield
        finally:
            trainer.__dict__.clear()
            trainer.__dict__.update(attributes)
            if schedule is not None:
                scheduler.load_state_dict(schedule)
            for generator, state in generators:
                generator.set_state(state)
            set_rng_state(random_state, devices)


def _needed_memory(
    trainer, store: OutputStore, counts: Dict[str, tuple], training: bool
) -> Tuple[int, int, Dict[str, int]]:
    """Main memory, disk space, and the size of each output at the end of an epoch."""
    outputs, memory, disk = {}, 0, 0
    for mode, (tried, steps) in counts.items():
        files = others = 0
        for (kept_mode, name), (movable, fixed, count) in store.kept.items():
            if kept_mode != mode:
                continue
            factor = steps / max(1, tried)
            files, others = files + movable * factor, others + fixed * factor + count * factor * _NUMBER
            if movable + fixed:
                outputs[name] = max(outputs.get(name, 0), int((movable + fixed) * factor))
        # The log of training is cleared before the validation.
        memory = max(memory, others + min(files, store.limit))
        disk = max(disk, files if files > store.limit else 0)
    if training:
        weights = sum(size_of(t) for t in (*trainer.model.parameters(), *trainer.model.buffers()))
        memory += 2 * weights  # the best weights, and the next ones before they replace them
        if getattr(trainer, "checkpoint_every", 0):
            states = getattr(trainer.optimizer, "state", {}).values()
            memory += weights + sum(map(size_of, states))
    return int(memory), int(disk), outputs


def smoke_test(trainer, loader, valid_loader, steps: int, valid_steps: int, **kwargs) -> SmokeReport:
    for name, value in (("steps", steps), ("valid_steps", valid_steps)):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer.")
    if trainer._run_state is not None:
        raise RuntimeError("smoke cannot be called during a run.")
    initialized = torch.distributed.is_available() and torch.distributed.is_initialized()
    if len(trainer.device) > 1 or (initialized and torch.distributed.get_world_size() > 1):
        raise NotImplementedError("smoke does not support training on several devices yet.")
    if trainer._several_processes and "LOCAL_RANK" in os.environ:
        raise NotImplementedError("smoke does not support torchrun yet.")
    if trainer.mode not in ("train", "test"):
        raise ValueError(f"Unexpected mode {trainer.mode}.")

    device = torch.device(trainer.device[trainer.primary_device_index])
    device = device if device.type == "cuda" else None
    loaders = [(loader, steps)]
    if valid_loader is not None and trainer.mode == "train":
        loaders.append((valid_loader, valid_steps))
    parts = [_FirstSteps(source, count, device) for source, count in loaders]
    if not all(map(len, parts)):
        raise ValueError("smoke needs loaders with at least one batch.")

    gpu_limit = gpu_peak = 0
    problems, counts, training = [], {}, trainer.mode == "train"
    if device is not None:
        gpu_limit = torch.cuda.mem_get_info(device)[0] + torch.cuda.memory_reserved(device)
        torch.cuda.reset_peak_memory_stats(device)
    try:
        with _unchanged(trainer, [source for source, _ in loaders]):
            trainer.loader, trainer.valid_loader = loader, valid_loader
            trainer._check_batch_size()
            trainer._data_count(initial=True)
            for part, (source, _) in zip(parts, loaders):
                if part is not parts[0]:
                    trainer.toggle("test")
                    trainer._validating = True
                trainer.run_epoch(part, **kwargs)
                counts[trainer.mode] = len(part), len(source)
                losses = [torch.as_tensor(x) for x in trainer._current_log().get("loss", []) if x is not None]
                if not all(torch.isfinite(loss).all() for loss in losses):
                    problems.append(f"The loss of the {trainer._pass_name()} pass is not a finite number.")
            store = trainer._outputs
            memory, disk, kept = _needed_memory(trainer, store, counts, training)
    except BaseException as error:
        error.add_note("Raised by Trainer.smoke, which restored the state of the trainer.")
        raise
    finally:
        if device is not None:
            gpu_peak = torch.cuda.max_memory_allocated(device)
            torch.cuda.empty_cache()

    for part, (source, _) in zip(parts, loaders):
        growth = part.growth()
        gpu_peak = max(gpu_peak, torch.cuda.memory_allocated(device) + growth * len(source)) if growth else gpu_peak
        if growth and gpu_peak > gpu_limit:
            problems.append(
                f"Every step keeps {_bytes(growth)} more GPU memory. Something holds tensors of earlier steps, for "
                "example a sum of losses without .item()."
            )
    memory_free = available_memory()
    directory = temporary_directory() if disk else None
    disk_free = 0 if directory is None else max(0, shutil.disk_usage(directory).free - store.reserve)
    if disk and disk > disk_free:
        memory, disk = memory + disk - store.limit, 0  # the outputs stay in main memory then
    if memory > memory_free:
        problems.append(f"An epoch needs {_bytes(memory)} of main memory, but only {_bytes(memory_free)} are free.")
    times = [part.seconds() for part in parts] + [0.0]
    report = SmokeReport(
        steps=len(loader),
        valid_steps=len(valid_loader) if len(loaders) > 1 else 0,
        step_seconds=times[0],
        valid_step_seconds=times[1],
        gpu_peak=gpu_peak,
        gpu_limit=gpu_limit,
        memory=memory,
        memory_free=memory_free,
        disk=disk,
        disk_free=disk_free,
        kept=kept,
        problems=tuple(problems),
        _names=("Training" if training else "Test", "Validation"),
    )
    print(report)
    if problems:
        raise RuntimeError("The training would fail. " + " ".join(problems))
    return report
