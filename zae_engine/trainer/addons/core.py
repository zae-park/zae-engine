import functools
import inspect
from typing import Any, Dict, FrozenSet, Optional, Tuple, Type
from abc import ABC, abstractmethod
from contextlib import nullcontext

from .._lifecycle import AddOnSpec, HookResult, TrainingContext, describe_addon
from .._trainer import T, Trainer


class AddOnBase(ABC):
    """
    Base class for defining add-ons for the Trainer class.

    Add-ons allow you to extend the functionality of the Trainer class dynamically.
    By inheriting from `AddOnBase`, subclasses can implement custom functionality
    that can be integrated into the Trainer workflow.

    Methods
    -------
    apply(cls, base_cls)
        Apply the add-on to the specified base class, modifying its behavior or adding
        new features. This method must be implemented by subclasses.

    Notes
    -----
    - Add-ons are designed to be composable, meaning you can apply multiple add-ons
      to a single Trainer class.
    - Subclasses must override the `apply` method to specify how the add-on modifies
      the behavior of the Trainer class.
    - Set `addon_spec` to declare a stable ID and relationships. Without it, the qualified class name is
      used and no interaction with other add-ons is declared. Subclasses inherit the declaration.
    - Use LifecycleAddon for work that only needs training events instead of method overrides.

    Examples
    --------
    >>> import torch
    >>> from zae_engine.trainer import Trainer
    >>> from zae_engine.trainer.addons import AddOnBase
    >>> class PrintLoss(AddOnBase):
    ...     @classmethod
    ...     def apply(cls, base_cls):
    ...         class TrainerWithPrintLoss(base_cls):
    ...             def __init__(self, *args, digits=2, **kwargs):
    ...                 super().__init__(*args, **kwargs)
    ...                 self.digits = digits
    ...
    ...             def logging(self, step_dict):
    ...                 super().logging(step_dict)
    ...                 print(f"loss {step_dict['loss'].item():.{self.digits}f}")
    ...
    ...         return TrainerWithPrintLoss
    ...
    >>> class Task(Trainer):
    ...     def train_step(self, batch):
    ...         return {"loss": self.model(batch).square().mean()}
    ...
    ...     def test_step(self, batch):
    ...         return self.train_step(batch)
    ...
    >>> model = torch.nn.Linear(2, 1, bias=False)
    >>> _ = torch.nn.init.ones_(model.weight)
    >>> optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    >>> trainer = Task.add_on(PrintLoss)(model, "cpu", "train", optimizer, digits=3)
    >>> trainer.run(n_epoch=1, loader=[torch.ones(4, 2), torch.ones(4, 2)])
    loss 4.000
    loss 1.440
    """

    addon_spec: Optional[AddOnSpec] = None

    @classmethod
    @abstractmethod
    def apply(cls, base_cls: Type[T]) -> Type[T]:
        """
        Apply the add-on modifications to a base class.

        This method is used to inject additional functionality or modify the behavior of the
        `Trainer` class. It returns a new class that combines the original `Trainer` with
        the behavior defined in the add-on.

        Parameters
        ----------
        base_cls : Type[T]
            The base class to which the add-on modifications will be applied. This is typically
            the `Trainer` class or a subclass of it.

        Returns
        -------
        Type[T]
            A new class that includes the functionality of the base class along with the
            additional behavior defined by the add-on.

        Notes
        -----
        - Subclasses of `AddOnBase` must implement this method to define how the add-on modifies
          the base class.
        - This method is typically called indirectly through the `Trainer.add_on` method.

        Examples
        --------
        Custom implementation in an add-on:

        >>> class CustomAddon(AddOnBase):
        >>>     @classmethod
        >>>     def apply(cls, base_cls):
        >>>         class TrainerWithCustomAddon(base_cls):
        >>>             def custom_method(self):
        >>>                 print("Custom method called")
        >>>         return TrainerWithCustomAddon

        Adding the custom add-on to a Trainer:

        >>> from zae_engine.trainer import Trainer
        >>> MyTrainer = Trainer.add_on(CustomAddon)
        >>> trainer = MyTrainer(model=my_model, device='cuda', optimizer=my_optimizer)
        >>> trainer.custom_method()  # Output: Custom method called
        """
        raise NotImplementedError("Add-on must implement the apply method.")


class LifecycleAddon(AddOnBase):
    """
    Base class for add-ons that observe a run through typed lifecycle hooks.

    Each Trainer instance owns a separate add-on instance. Keyword-only parameters of the
    add-on's __init__ become keyword arguments of the extended Trainer. They must not repeat a
    parameter of the Trainer classes. Names that a class reads from ``**kwargs`` cannot be detected.

    Attributes
    ----------
    addon_spec : AddOnSpec
        Declare a stable ID when payloads are read by others or state is saved.
    payload_type : type, optional
        Type accepted in HookResult.payload. Prefer a frozen dataclass.
    state_version : int
        Positive version stored with state_dict. Increase it when the state format changes.

    Notes
    -----
    - Trainer.run calls on_start once, then on_epoch_start for every attempted pass, on_batch_end after
      every logged batch including validation, and on_epoch_commit after validation, the scheduler, progress
      and check_better. Test mode has no commits.
    - on_stop is called once if a run with a stop request ends without an error. on_error receives any
      exception, which is then raised again.
    - Hooks run in the order the add-ons were applied. cleanup runs once in reverse order, only for add-ons
      whose on_start returned. An on_start that raises must release what it acquired.
    - Errors in on_error or cleanup never replace the original one. They are attached to it as notes.
    - Direct run_epoch, run_batch and inference calls emit no events. Neither do Trainer subclasses that
      replace run without calling super. Replacing run_epoch loses the batch events.
    - Acquire resources in on_start, not in __init__, so that every worker process owns its own.
    - Read counters from the context. Do not change them through the trainer.

    Examples
    --------
    >>> import torch
    >>> from zae_engine.trainer import Trainer
    >>> from zae_engine.trainer.addons import AddOnSpec, HookResult, LifecycleAddon
    >>> class LossLimit(LifecycleAddon):
    ...     addon_spec = AddOnSpec("my_project.loss_limit")
    ...
    ...     def __init__(self, *, max_loss=10.0):
    ...         self.max_loss = max_loss
    ...
    ...     def on_batch_end(self, trainer, context):
    ...         if context.metrics.get("loss", 0.0) > self.max_loss:
    ...             return HookResult(stop="loss limit exceeded")
    ...
    >>> class Task(Trainer):
    ...     def train_step(self, batch):
    ...         return {"loss": self.model(batch).square().mean()}
    ...
    ...     def test_step(self, batch):
    ...         return self.train_step(batch)
    ...
    >>> model = torch.nn.Linear(2, 1)
    >>> optimizer = torch.optim.SGD(model.parameters(), lr=0.001)
    >>> trainer = Task.add_on(LossLimit)(model, "cpu", "train", optimizer, max_loss=5.0)
    >>> trainer.run(n_epoch=3, loader=[torch.full((4, 2), 1000.0)])
    >>> trainer.stop_reason
    'loss limit exceeded'
    """

    payload_type: Optional[type] = None
    state_version: int = 1
    _trainer_methods: Tuple[str, ...] = ()  # methods of the add-on that the trainer gets as well, for settings

    @classmethod
    def apply(cls, base_cls: Type[T]) -> Type[T]:
        """Return a Trainer subclass that creates and registers one add-on per instance."""
        addon_id = describe_addon(cls).id
        options = set()
        for name, parameter in inspect.signature(cls).parameters.items():
            if parameter.kind is parameter.KEYWORD_ONLY:
                options.add(name)
            elif parameter.kind not in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD):
                raise TypeError(f"{cls.__qualname__}.__init__ parameter {name!r} must be keyword-only.")
        taken: FrozenSet[str] = getattr(base_cls, "_lifecycle_options", frozenset())
        if options & taken:
            raise ValueError(f"Add-on {addon_id!r} reuses options of another add-on: {sorted(options & taken)}.")
        # Taking a parameter that a Trainer class already accepts would silently hide it from that class.
        for owner in base_cls.__mro__:
            init = vars(owner).get("__init__")
            used = options & inspect.signature(init).parameters.keys() if inspect.isfunction(init) else set()
            if owner.__module__ == Trainer.__module__:
                used -= {"log_every"}  # newer than add-ons that may have this option, and only for the display
            if used:
                raise ValueError(f"Add-on {addon_id!r} options {sorted(used)} are parameters of {owner.__qualname__}.")

        hidden = [name for name in cls._trainer_methods if hasattr(base_cls, name)]
        if hidden and not options:  # with options, the method of the user stays and the options do the same
            raise ValueError(f"{base_cls.__qualname__} already has the methods {hidden}, which {addon_id!r} adds.")

        def forward(method):
            @functools.wraps(method)
            def call(self, *args, **kwargs):
                return method(dict(self._lifecycle_addons)[addon_id], *args, **kwargs)

            return call

        class LifecycleTrainer(base_cls):
            _lifecycle_options = taken | options

            def __init__(self, *args, **kwargs):
                addon = cls(**{name: kwargs.pop(name) for name in options & kwargs.keys()})
                super().__init__(*args, **kwargs)
                self._register_addon(addon_id, addon)

        for name in set(cls._trainer_methods) - set(hidden):
            setattr(LifecycleTrainer, name, forward(getattr(cls, name)))
        return LifecycleTrainer

    def on_start(self, trainer: T, context: TrainingContext) -> Optional[HookResult]:
        """Acquire resources before the first epoch."""

    def on_epoch_start(self, trainer: T, context: TrainingContext) -> Optional[HookResult]:
        """Called before each pass over the main loader."""

    def on_batch_end(self, trainer: T, context: TrainingContext) -> Optional[HookResult]:
        """Called after each logged training, validation or test batch."""

    def on_epoch_commit(self, trainer: T, context: TrainingContext) -> Optional[HookResult]:
        """Called after a training epoch is counted as completed."""

    def on_stop(self, trainer: T, context: TrainingContext) -> Optional[HookResult]:
        """Called when a requested stop ended the run."""

    def on_error(self, trainer: T, context: TrainingContext, error: BaseException) -> None:
        """Called when the run failed. The error is raised again afterwards."""

    def cleanup(self, trainer: T, context: TrainingContext) -> None:
        """Release resources acquired in on_start."""

    def _starting_workers(self, loader):
        """Context in which a loader starts its workers."""
        return nullcontext()

    def state_dict(self) -> Dict[str, Any]:
        """Return the state to save. The default is stateless."""
        return {}

    def load_state_dict(self, state: Dict[str, Any], version: int) -> None:
        """Restore state written by this or an older state_version."""
        if state:
            raise ValueError(f"{type(self).__qualname__} does not define how to load its state.")
