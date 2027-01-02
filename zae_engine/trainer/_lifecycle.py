"""Typed add-on contract and the per-run lifecycle driven by Trainer.run."""

import threading
from contextlib import contextmanager
from dataclasses import dataclass, field, fields
from numbers import Real
from types import MappingProxyType
from typing import Any, Callable, FrozenSet, Iterable, List, Mapping, Optional, Type, TypeVar

import torch
import torch.distributed as dist

P = TypeVar("P")


@dataclass(frozen=True)
class AddOnSpec:
    """
    Immutable declaration of one add-on and its relationships.

    Trainer.add_on checks relationships and derives the order from them. See AddOnMerger.

    Parameters
    ----------
    id : str
        Stable identifier without whitespace. It names the add-on's payload and saved state.
    provides, requires, optional : iterable of str
        Capabilities offered, needed, and used only when another add-on offers them.
    exclusive : iterable of str
        Capabilities that only one add-on of a Trainer may offer. They are added to provides.
    conflicts, before, after : iterable of str
        IDs of add-ons that cannot be combined with this one, or that are applied after or before it.

    Examples
    --------
    >>> from zae_engine.trainer.addons import AddOnSpec
    >>> spec = AddOnSpec("my_project.notifier", requires={"checkpoint"}, after={"zae.state_manager"})
    >>> spec.id
    'my_project.notifier'
    """

    id: str
    provides: FrozenSet[str] = frozenset()
    requires: FrozenSet[str] = frozenset()
    optional: FrozenSet[str] = frozenset()
    exclusive: FrozenSet[str] = frozenset()
    conflicts: FrozenSet[str] = frozenset()
    before: FrozenSet[str] = frozenset()
    after: FrozenSet[str] = frozenset()

    def __post_init__(self):
        self._check_name("id", self.id)
        for f in fields(self)[1:]:
            names = getattr(self, f.name)
            # A bare string is iterable and would silently become single characters.
            if isinstance(names, (str, bytes)) or not isinstance(names, Iterable):
                raise TypeError(f"AddOnSpec.{f.name} must be an iterable of strings, got {names!r}.")
            names = frozenset(names)
            for name in names:
                self._check_name(f.name, name)
            object.__setattr__(self, f.name, names)
        object.__setattr__(self, "provides", self.provides | self.exclusive)
        for name in ("conflicts", "before", "after"):
            if self.id in getattr(self, name):
                raise ValueError(f"Add-on {self.id!r} refers to itself in {name}.")
        for left, right in (
            ("before", "after"),
            ("requires", "optional"),
            ("provides", "requires"),
            ("provides", "optional"),
        ):
            both = getattr(self, left) & getattr(self, right)
            if both:
                raise ValueError(f"Add-on {self.id!r} lists {sorted(both)} in both {left} and {right}.")

    @staticmethod
    def _check_name(field_name, value):
        if not isinstance(value, str):
            raise TypeError(f"AddOnSpec.{field_name} must contain strings, got {value!r}.")
        if not value or any(c.isspace() for c in value):
            raise ValueError(f"AddOnSpec.{field_name} must not be empty or contain whitespace, got {value!r}.")


def describe_addon(add_on: type) -> AddOnSpec:
    """Return the declared spec, or one using the qualified class name for legacy add-ons."""
    if not isinstance(add_on, type):
        add_on = type(add_on)  # add_on has always accepted instances, as apply is a classmethod
    spec = getattr(add_on, "addon_spec", None)
    if spec is None:
        return AddOnSpec(f"{add_on.__module__}.{add_on.__qualname__}")
    if not isinstance(spec, AddOnSpec):
        raise TypeError(f"{add_on.__qualname__}.addon_spec must be an AddOnSpec, got {type(spec).__name__}.")
    return spec


@dataclass(frozen=True)
class HookResult:
    """
    Optional return value of a lifecycle hook.

    Parameters
    ----------
    payload : object, optional
        Value published under the add-on's ID. Requires a matching LifecycleAddon.payload_type.
        None keeps the previous payload.
    stop : str, optional
        Reason for asking the current run to stop at the next safe batch boundary.

    Examples
    --------
    >>> from zae_engine.trainer.addons import HookResult
    >>> def on_batch_end(trainer, context):  # a hook of a lifecycle add-on
    ...     if context.optimizer_updates >= 1000:
    ...         return HookResult(stop="1000 updates done")
    ...
    >>> HookResult(payload={"best": 0.1})  # a value for later add-ons
    HookResult(payload={'best': 0.1}, stop=None)
    """

    payload: Any = None
    stop: Optional[str] = None

    def __post_init__(self):
        if self.stop is not None and (not isinstance(self.stop, str) or not self.stop):
            raise ValueError("HookResult.stop must be a nonempty reason.")


@dataclass(frozen=True)
class TrainingContext:
    """
    Read-only snapshot of one Trainer passed to every lifecycle hook.

    Attributes
    ----------
    mode : str
        'train' or 'test'. Validation batches report 'test'.
    completed_epochs, consumed_batches, optimizer_updates : int
        Core counters with the same meaning as in ProgressChecker.
    rank, world_size : int
        Values of the default process group, or 0 and 1 without one.
    metrics : Mapping[str, float]
        Scalars of the event. Batch events carry the values logged for that batch. Epoch
        commits carry ``loss`` and the epoch metrics prefixed with ``train_`` or ``test_``.
        Other events carry none.
    stop_reason : str or None
        First stop reason of this run.

    Examples
    --------
    A hook of a lifecycle add-on receives it:

    >>> import torch
    >>> from zae_engine.trainer import Trainer
    >>> from zae_engine.trainer.addons import AddOnSpec, LifecycleAddon
    >>> class Report(LifecycleAddon):
    ...     addon_spec = AddOnSpec("my_project.report")
    ...
    ...     def on_epoch_commit(self, trainer, context):
    ...         print(context.completed_epochs, context.optimizer_updates, sorted(context.metrics))
    ...
    >>> class Task(Trainer):
    ...     def train_step(self, batch):
    ...         return {"loss": self.model(batch).square().mean()}
    ...
    ...     def test_step(self, batch):
    ...         return self.train_step(batch)
    ...
    >>> model = torch.nn.Linear(2, 1)
    >>> optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    >>> trainer = Task.add_on(Report)(model, "cpu", "train", optimizer)
    >>> trainer.run(n_epoch=2, loader=[torch.ones(4, 2)] * 3)
    1 3 ['loss']
    2 6 ['loss']
    """

    mode: str
    completed_epochs: int
    consumed_batches: int
    optimizer_updates: int
    rank: int = 0
    world_size: int = 1
    metrics: Mapping[str, float] = field(default_factory=lambda: MappingProxyType({}))
    stop_reason: Optional[str] = None
    _payloads: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}), repr=False)

    @property
    def stop_requested(self) -> bool:
        """Whether the current run was asked to stop."""
        return self.stop_reason is not None

    def payload(self, addon_id: str, payload_type: Type[P]) -> Optional[P]:
        """Return the latest payload published by an add-on in this run, or None if there is none."""
        value = self._payloads.get(addon_id)
        if value is not None and not isinstance(value, payload_type):
            raise TypeError(
                f"Payload of {addon_id!r} is {type(value).__name__}, but {payload_type.__name__} was requested."
            )
        return value


def _scalars(values: Mapping[str, Any], prefix: str = "") -> dict:
    result = {}
    for key, value in values.items():
        if isinstance(value, torch.Tensor):
            if value.numel() != 1 or value.is_complex():
                continue
            value = value.item()
        if isinstance(value, Real):
            result[f"{prefix}{key}"] = float(value)
    return result


class RunState:
    """Stop request, payloads and started add-ons of a single Trainer.run call."""

    def __init__(self, trainer, addons):
        self.trainer = trainer
        self.addons = addons  # (id, add-on) pairs in declared order
        self.started: List[tuple] = []
        self.payloads = {}
        self.stop_reason: Optional[str] = None
        self.interrupted = False
        self.paused = False
        self.epochs = self.batch = self.batches = 0  # the goal, and the position in the current pass
        self._teardown = threading.Lock()  # taken by whoever ends the add-ons

    def context(self, metrics: Optional[Mapping[str, float]] = None) -> TrainingContext:
        progress = self.trainer.progress_checker
        distributed = dist.is_available() and dist.is_initialized()
        return TrainingContext(
            mode=self.trainer.mode,
            completed_epochs=progress.completed_epochs,
            consumed_batches=progress.consumed_batches,
            optimizer_updates=progress.optimizer_updates,
            rank=dist.get_rank() if distributed else 0,
            world_size=dist.get_world_size() if distributed else 1,
            metrics=MappingProxyType(dict(metrics or {})),
            stop_reason=self.stop_reason,
            _payloads=MappingProxyType(dict(self.payloads)),
        )

    @contextmanager
    def pause(self):
        """Keep batches run by hooks or inference out of the lifecycle of this run."""
        paused, self.paused = self.paused, True
        try:
            yield
        finally:
            self.paused = paused

    def request_stop(self, reason: str) -> None:
        if self.stop_reason is None:
            self.stop_reason = reason

    def _call(self, addon_id, addon, event, metrics=None):
        with self.pause():
            result = getattr(addon, event)(self.trainer, self.context(metrics))
        if event == "on_start":
            # Resources exist from here on, even if the result below is rejected.
            self.started.append((addon_id, addon))
        if result is None:
            return
        if not isinstance(result, HookResult):
            raise TypeError(f"{addon_id}.{event} must return HookResult or None, got {type(result).__name__}.")
        if result.payload is not None:
            expected = addon.payload_type
            if expected is None or not isinstance(result.payload, expected):
                raise TypeError(
                    f"{addon_id}.{event} published {type(result.payload).__name__}, "
                    f"but its payload_type is {getattr(expected, '__name__', expected)}."
                )
            self.payloads[addon_id] = result.payload
        if result.stop is not None:
            self.request_stop(result.stop)

    def dispatch(self, event: str, metrics: Optional[Callable[[], Mapping[str, float]]] = None) -> None:
        """Call one hook on every started add-on in declared order."""
        if self.started:
            values = metrics() if metrics is not None else None
            for addon_id, addon in self.started:
                self._call(addon_id, addon, event, values)

    @contextmanager
    def session(self):
        """Start add-ons, report a stop or an error, and always clean up what was started."""
        error = mine = None
        try:
            for addon_id, addon in self.addons:
                self._call(addon_id, addon, "on_start")
            yield self
            if self.stop_reason is not None:
                self.dispatch("on_stop")
        except BaseException as e:
            error = e
            mine = self._teardown.acquire(blocking=False)
            if mine:
                self._report(error)
            raise
        finally:
            if mine is None:
                mine = self._teardown.acquire(blocking=False)
            first = self._clean_up(error) if mine else None
            if error is None and first is not None:
                raise first

    def abandon(self, error: BaseException) -> bool:
        """End the add-ons from another thread if the session itself is stuck. False if it is already ending."""
        if not self._teardown.acquire(blocking=False):
            return False
        self._report(error)
        self._clean_up(error)
        return True

    def _report(self, error: BaseException) -> None:
        for addon_id, addon in self.started:
            self._guard(error, addon_id, "on_error", lambda: addon.on_error(self.trainer, self.context(), error))

    def _clean_up(self, error: Optional[BaseException]) -> Optional[BaseException]:
        """Clean up in reverse order and return the first failure."""
        first = None
        while self.started:
            addon_id, addon = self.started.pop()
            failure = self._guard(
                error or first, addon_id, "cleanup", lambda: addon.cleanup(self.trainer, self.context())
            )
            first = first or failure
        return first

    def _guard(self, primary, addon_id, event, call):
        """Run a teardown hook without hiding the primary error or skipping later add-ons."""
        try:
            with self.pause():
                call()
        except BaseException as e:
            if primary is not None:
                primary.add_note(f"Add-on {addon_id!r} also failed in {event}: {e!r}")
            return e
        return None
