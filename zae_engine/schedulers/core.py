from typing import TypeVar
from abc import ABC, abstractmethod

from torch.optim import lr_scheduler, Optimizer

T = TypeVar("T", bound="SchedulerBase")


class SchedulerBase(lr_scheduler.LRScheduler, ABC):
    """
    Base class for learning rate schedulers.

    This class extends PyTorch's LRScheduler and adds additional functionality
    for custom learning rate scheduling.

    Parameters
    ----------
    optimizer : Optimizer
        The optimizer for which to schedule the learning rate.
    total_iters : int
        The total number of iterations for the scheduler.
    eta_min : float
        The minimum learning rate.
    last_epoch : int, optional
        The index of the last epoch. Default is -1.

    Attributes
    ----------
    optimizer : Optimizer
        The optimizer being used.
    total_iters : int
        The total number of iterations for the scheduler.
    eta_min : float
        The minimum learning rate.
    last_epoch : int
        The index of the last epoch.
    _step_count : int
        The step count for the scheduler.

    Examples
    --------
    >>> import torch
    >>> from zae_engine.schedulers import SchedulerBase
    >>> class Linear(SchedulerBase):
    ...     def get_lr(self):
    ...         rest = max(0, 1 - self._step_count / self.total_iters)
    ...         return [self.eta_min + (lr - self.eta_min) * rest for lr in self.base_lrs]
    ...
    >>> optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1.0)
    >>> scheduler = Linear(optimizer, total_iters=4, eta_min=0.0)
    >>> for _ in range(4):
    ...     print(scheduler.get_last_lr())
    ...     optimizer.step()
    ...     scheduler.step()
    ...
    [0.75]
    [0.5]
    [0.25]
    [0.0]
    """

    def __init__(self, optimizer: Optimizer, total_iters: int, eta_min: float, last_epoch: int = -1):
        """
        optimizer: Adam, AdamW, ...
        total_steps: # of steps.
        eta_max: Minimum value of learning rate.
        """
        self.optimizer = optimizer
        self.total_iters = total_iters
        self.eta_min = eta_min
        self.last_epoch = last_epoch
        self._step_count = 0
        # super(SchedulerBase, self).__init__(optimizer, last_epoch)
        lr_scheduler.LRScheduler.__init__(self, optimizer=optimizer, last_epoch=last_epoch)

    @abstractmethod
    def get_lr(self):
        """
        Get the learning rate for the current epoch.

        Returns
        -------
        float
            The learning rate for the current epoch.
        """
        return 1.0


class SchedulerChain(SchedulerBase):
    """
    Chain multiple learning rate schedulers together.

    This class allows you to chain multiple learning rate schedulers so that
    they are applied sequentially.

    Parameters
    ----------
    *schedulers : SchedulerBase
        The schedulers to chain together.

    Attributes
    ----------
    schedulers : list of SchedulerBase
        The list of chained schedulers.
    optimizer : Optimizer
        The optimizer being used.
    next_iters : list of int
        The iteration counts at which to switch to the next scheduler.
    total_iters : int
        The total number of iterations for the entire chain of schedulers.
    i_scheduler : int
        The index of the current scheduler in the chain.

    Examples
    --------
    >>> import torch
    >>> from zae_engine.schedulers import CosineAnnealingScheduler, SchedulerChain, WarmUpScheduler
    >>> optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1.0)
    >>> scheduler = SchedulerChain(WarmUpScheduler(optimizer, 2), CosineAnnealingScheduler(optimizer, 4))
    >>> for _ in range(6):
    ...     print(round(scheduler.get_last_lr()[0], 3))
    ...     optimizer.step()
    ...     scheduler.step()
    ...
    0.5
    1.0
    0.854
    0.5
    0.146
    0.0
    """

    # Only these fields are restored. Other fields belong to torch internals that
    # differ between torch versions (for example verbose or _is_initial).
    _STATE_FIELDS = ("next_iters", "total_iters", "i_scheduler", "base_lrs", "last_epoch", "_step_count")

    def __init__(self, *schedulers: SchedulerBase):
        self.schedulers = schedulers
        self.optimizer = self.sanity_check()

        iters = [s.total_iters for s in self.schedulers]
        accumulate_iters = [sum(iters[: i + 1]) for i in range(len(iters))]
        self.next_iters, self.total_iters = accumulate_iters[:-1], accumulate_iters[-1]

        self.i_scheduler = 0
        lr_scheduler.LRScheduler.__init__(self, optimizer=self.optimizer, last_epoch=-1)

    def _initial_step(self):
        """Select the first child's initial rates without consuming an optimizer update."""
        # All children have already initialized the shared optimizer. The last
        # child wrote its rates last, so restore the first child's cached rates.
        self._step_count = 1
        self._activate_child()

    def _activate_child(self):
        """Use the already-initialized first rate of this segment for its first update."""
        self._last_lr = list(self.schedulers[self.i_scheduler].get_last_lr())
        for group, lr in zip(self.optimizer.param_groups, self._last_lr):
            group["lr"] = lr

    @staticmethod
    def _scheduler_type(scheduler):
        cls = type(scheduler)
        return f"{cls.__module__}.{cls.__qualname__}"

    def state_dict(self):
        """Return data-only state; never embed child scheduler or optimizer objects.

        Reconstruct the same chain and restore the optimizer before loading this
        state, as with other PyTorch schedulers. Child states must themselves
        support restricted torch serialization.
        """
        chain = super().state_dict()
        del chain["schedulers"]
        return {
            "version": 1,
            "chain": chain,
            "children": [
                {"type": self._scheduler_type(child), "state": child.state_dict()} for child in self.schedulers
            ],
        }

    @classmethod
    def _current_rates(cls, state):
        """Find the current rates in a child state, descending into nested chains."""
        while isinstance(state, dict) and "children" in state:
            chain, children = state.get("chain"), state["children"]
            if isinstance(chain, dict) and chain.get("_last_lr") is not None:
                return chain["_last_lr"]
            try:
                state = children[chain["i_scheduler"]]["state"]
            except (IndexError, KeyError, TypeError):
                return None
        return state.get("_last_lr") if isinstance(state, dict) else None

    def _validated_state(self, state_dict):
        """Validate topology before changing any of the existing child objects."""
        if not isinstance(state_dict, dict):
            raise ValueError("SchedulerChain state must be a dictionary")
        if "version" not in state_dict:
            # Older trusted callers may have already deserialized a raw pickle.
            # This does not enable object deserialization in the safe loader.
            legacy = state_dict.get("schedulers")
            if not isinstance(legacy, (tuple, list)) or not all(
                isinstance(s, lr_scheduler.LRScheduler) for s in legacy
            ):
                raise ValueError("Unsupported legacy SchedulerChain state")
            state_dict = {
                "version": 1,
                "chain": {k: v for k, v in state_dict.items() if k != "schedulers"},
                "children": [{"type": self._scheduler_type(child), "state": child.state_dict()} for child in legacy],
            }
        if type(state_dict.get("version")) is not int or state_dict["version"] != 1:
            raise ValueError("Unsupported SchedulerChain state version")
        chain, children = state_dict.get("chain"), state_dict.get("children")
        if (
            not isinstance(chain, dict)
            or not chain.keys() >= set(self._STATE_FIELDS)
            or chain.keys() & {"optimizer", "schedulers"}
        ):
            raise ValueError("Invalid SchedulerChain state fields")
        if chain["total_iters"] != self.total_iters or chain["next_iters"] != self.next_iters:
            raise ValueError("SchedulerChain segment lengths do not match")
        if not isinstance(children, (list, tuple)) or len(children) != len(self.schedulers):
            raise ValueError("SchedulerChain child count does not match")
        index, count = chain["i_scheduler"], chain["_step_count"]
        if type(index) is not int or not 0 <= index < len(self.schedulers):
            raise ValueError("Invalid SchedulerChain active child")
        # An explicit step(epoch) is allowed beyond total_iters by the existing API.
        if type(count) is not int or count < 1 or index != sum(b < count for b in self.next_iters):
            raise ValueError("Invalid SchedulerChain progress")
        last_lr = chain.get("_last_lr")
        if last_lr is None:
            # Chains saved by zae-engine 0.7.6 kept the current rates only in the active child.
            active = children[index]
            active_state = active.get("state") if isinstance(active, dict) else None
            last_lr = self._current_rates(active_state)
        chain = {**{name: chain[name] for name in self._STATE_FIELDS}, "_last_lr": last_lr}
        for rates in (chain["base_lrs"], chain["_last_lr"]):
            if not isinstance(rates, (list, tuple)) or len(rates) != len(self.optimizer.param_groups):
                raise ValueError("SchedulerChain optimizer group count does not match")
        for child, record in zip(self.schedulers, children):
            if not isinstance(record, dict) or record.get("type") != self._scheduler_type(child):
                raise ValueError("SchedulerChain child type does not match")
            child_state = record.get("state")
            if not isinstance(child_state, dict) or "optimizer" in child_state:
                raise ValueError("Invalid SchedulerChain child state")
            if isinstance(child, SchedulerChain):
                child._validated_state(child_state)
            else:
                # Torch schedulers such as LinearLR have total_iters but no eta_min.
                for name in ("total_iters", "eta_min"):
                    if child_state.get(name) != getattr(child, name, None):
                        raise ValueError("SchedulerChain child configuration does not match")
                for name in ("base_lrs", "_last_lr"):
                    rates = child_state.get(name)
                    if not isinstance(rates, (list, tuple)) or len(rates) != len(self.optimizer.param_groups):
                        raise ValueError("SchedulerChain child optimizer group count does not match")
        return chain, children

    def load_state_dict(self, state_dict):
        """Restore progress into the original children, preserving optimizer identity."""
        chain, children = self._validated_state(state_dict)
        for child, record in zip(self.schedulers, children):
            child.load_state_dict(record["state"])
        super().load_state_dict(chain)

    def sanity_check(self):
        """
        Check that all schedulers use the same optimizer.

        Returns
        -------
        Optimizer
            The common optimizer used by all schedulers.

        Raises
        ------
        AssertionError
            If multiple optimizers are detected.
        """
        # Check given schedulers for same optimizer
        opts = [s.optimizer for s in self.schedulers]
        cnt = len(set([id(o) for o in opts]))
        assert cnt == 1, (
            f"The given schedulers were expected to use single optimizer, "
            f"but {cnt} optimizers were detected: {opts}"
        )
        return opts[0]

    def step(self, epoch=None):
        """
        Perform a step of the scheduler.

        Parameters
        ----------
        epoch : int, optional
            The current epoch. If None, use the internal step count.
        """
        if epoch is None and self._step_count >= self.total_iters:
            # No next update in the chain. Keep the final rate instead of extrapolating.
            return
        if self._step_count in self.next_iters:
            self.i_scheduler += 1
            if epoch is None:
                self._activate_child()
                self._step_count += 1
                return
        self.schedulers[self.i_scheduler].step(epoch)
        self._last_lr = list(self.schedulers[self.i_scheduler].get_last_lr())
        self._step_count += 1

    def get_lr(self):
        """
        Get the learning rate for the current epoch.

        Returns
        -------
        float
            The learning rate for the current epoch.
        """
        return self.schedulers[self.i_scheduler].get_lr()
