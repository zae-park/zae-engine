import math

from torch.optim import Optimizer
from . import core


class WarmUpScheduler(core.SchedulerBase):
    """
    Increase the learning rate linearly from close to ``eta_min`` to that of the optimizer.

    Parameters
    ----------
    optimizer : Optimizer
        The optimizer whose learning rates are scheduled.
    total_iters : int
        The number of steps of the schedule.
    eta_min : float, optional
        The lowest learning rate. Default is 0.
    last_epoch : int, optional
        The index of the last step. Default is -1, which starts from the beginning.

    Examples
    --------
    >>> import torch
    >>> from zae_engine.schedulers import WarmUpScheduler
    >>> optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1.0)
    >>> scheduler = WarmUpScheduler(optimizer, total_iters=4)
    >>> for _ in range(4):
    ...     print(scheduler.get_last_lr())
    ...     optimizer.step()
    ...     scheduler.step()
    ...
    [0.25]
    [0.5]
    [0.75]
    [1.0]
    """

    def __init__(self, optimizer: Optimizer, total_iters, eta_min: float = 0, last_epoch: int = -1):
        super(WarmUpScheduler, self).__init__(optimizer, total_iters, eta_min, last_epoch)

    def get_lr(self):
        return [self.eta_min + (lr - self.eta_min) * self._step_count / self.total_iters for lr in self.base_lrs]


class CosineAnnealingScheduler(core.SchedulerBase):
    """
    Decrease the learning rate from that of the optimizer to ``eta_min``, along half a period of a cosine.

    Parameters
    ----------
    optimizer : Optimizer
        The optimizer whose learning rates are scheduled.
    total_iters : int
        The number of steps of the schedule.
    eta_min : float, optional
        The last learning rate. Default is 0.
    last_epoch : int, optional
        The index of the last step. Default is -1, which starts from the beginning.

    Examples
    --------
    >>> import torch
    >>> from zae_engine.schedulers import CosineAnnealingScheduler
    >>> optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1.0)
    >>> scheduler = CosineAnnealingScheduler(optimizer, total_iters=4)
    >>> for _ in range(4):
    ...     print(round(scheduler.get_last_lr()[0], 3))
    ...     optimizer.step()
    ...     scheduler.step()
    ...
    0.854
    0.5
    0.146
    0.0
    """

    def __init__(self, optimizer: Optimizer, total_iters, eta_min: float = 0, last_epoch: int = -1):
        super(CosineAnnealingScheduler, self).__init__(optimizer, total_iters, eta_min, last_epoch)

    def get_lr(self):
        lrs = []
        for lr in self.base_lrs:
            radian = math.pi * self._step_count / self.total_iters
            annealing = 0.5 * (math.cos(radian) + 1)
            offset = self.eta_min
            lrs.append(offset + (lr - offset) * annealing)
        return lrs
