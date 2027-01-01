"""What Trainer keeps of every step: small, and quick to show in long epochs."""

from array import array
from typing import Any, Dict, Iterable, Optional, Tuple

import numpy as np
import torch

_PACKED_TYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)  # a double holds their exact values


class PackedLosses:
    """Losses as plain numbers. A tensor needs about 60 times the memory."""

    def __init__(self):
        self.values, self.dtype = array("d"), None

    def add(self, loss: Any) -> bool:
        """Keep the loss, or return False if only a list can keep it as it is."""
        if type(loss) is not torch.Tensor or loss.ndim or loss.dtype not in _PACKED_TYPES:
            return False
        if loss.requires_grad or loss.device.type != "cpu" or (self.values and loss.dtype != self.dtype):
            return False
        self.dtype = loss.dtype
        self.values.append(loss.item())
        return True

    def unpack(self) -> list:
        if not self.values:
            return []
        with torch.inference_mode(False):  # otherwise the tensors could never be used for training
            tensors = torch.tensor(self.values, dtype=self.dtype, device="cpu").unbind()
            return [tensor.clone() for tensor in tensors]


class LossHistory:
    """
    Attribute of Trainer with a list of losses. It is packed until somebody reads it, and an ordinary list afterwards.

    The value stays in ``__dict__`` under the name of the attribute, where copies and other processes find it.
    """

    def __set_name__(self, owner, name):
        self.name = name

    def __get__(self, trainer, owner=None):
        if trainer is None:
            return self
        try:
            value = trainer.__dict__[self.name]
        except KeyError:
            raise AttributeError(f"{type(trainer).__name__!r} object has no attribute {self.name!r}") from None
        if isinstance(value, PackedLosses):
            value = trainer.__dict__[self.name] = value.unpack()
        return value

    def __set__(self, trainer, value):
        trainer.__dict__[self.name] = value

    def __delete__(self, trainer):
        if trainer.__dict__.pop(self.name, self) is self:
            raise AttributeError(self.name)


def without_rest(values: Iterable[Any]) -> list:
    """
    Copy tensors that are small parts of a larger one, which they would keep in memory.

    Nothing is copied if the values of this step need the larger tensor anyway.
    """
    values = list(values)
    used: Dict[int, int] = {}
    parts = {}
    for i, value in enumerate(values):
        if type(value) is torch.Tensor and value.layout is torch.strided and value.device.type == "cpu":
            storage = value.untyped_storage()
            key, size = storage.data_ptr(), value.numel() * value.element_size()
            used[key] = used.get(key, 0) + size
            if size < storage.nbytes():
                parts[i] = key, storage.nbytes()
    for i, (key, size) in parts.items():
        if used[key] < size:
            values[i] = values[i].clone()
    return values


def _sum_and_count(value: Any) -> Optional[Tuple[float, int]]:
    if isinstance(value, torch.Tensor):
        if value.layout is not torch.strided or value.is_quantized or value.is_complex() or not value.numel():
            return None
        return (value.sum(dtype=torch.float64).item() if value.ndim else float(value.item())), value.numel()
    if isinstance(value, np.ndarray):
        return (float(value.sum(dtype=np.float64)), value.size) if value.dtype.kind in "biuf" and value.size else None
    if isinstance(value, (bool, int, float, np.bool_, np.integer, np.floating)):
        return float(value), 1
    return None


class RunningMeans:
    """Means of growing lists. Each call reads only what is new."""

    def __init__(self):
        self._known: Dict[Any, tuple] = {}

    def clear(self) -> None:
        self._known.clear()

    def __call__(self, key: Any, values: list) -> Any:
        identity, done, last, total, count = self._known.get(key, (None, 0, None, 0.0, 0))
        if identity != id(values):
            done, last, total, count = 0, None, 0.0, 0
        elif done is None:
            return np.mean(values)
        elif len(values) < done or (done and values[done - 1] is not last):  # somebody changed the list
            done, total, count = 0, 0.0, 0
        try:
            for value in values[done:]:
                part = _sum_and_count(value)
                if part is None:
                    break
                total, count = total + part[0], count + part[1]
            else:
                if count:
                    self._known[key] = id(values), len(values), values[-1], total, count
                    return total / count
        except (OverflowError, RuntimeError):
            pass
        self._known[key] = id(values), None, None, 0.0, 0  # numpy decides, as for any other value
        return np.mean(values)


def record_loss(trainer, name: str, loss: Any) -> None:
    history = trainer.__dict__.get(name)
    if not (isinstance(history, PackedLosses) and history.add(loss)):
        getattr(trainer, name).append(loss)
