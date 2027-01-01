"""What Trainer keeps of every step: small, and quick to show in long epochs."""

import ctypes
import mmap
import os
import shutil
import sys
import tempfile
import warnings
from array import array
from collections import defaultdict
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

    def moved(self, lists: Iterable[list]) -> None:
        """Accept the last values of these lists as known, because only their place in memory changed."""
        lists = {id(values): values for values in lists}
        for key, (identity, done, _, *rest) in self._known.items():
            if done and identity in lists and done <= len(lists[identity]):
                self._known[key] = identity, done, lists[identity][done - 1], *rest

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


def is_output(value: Any) -> bool:
    """Whether a value of a step is data rather than a number. Only data can fill the memory."""
    if isinstance(value, torch.Tensor):
        return value.numel() != 1
    return isinstance(value, (list, tuple, dict)) or (isinstance(value, np.ndarray) and value.size != 1)


class StepLog(defaultdict):
    """Lists of everything that the steps of a pass returned, except for outputs that nobody uses."""

    def __init__(self, *_):
        super().__init__(list)
        self.dropped: Dict[str, Optional[list]] = {}  # sum and count of the values, or None without a mean

    def __reduce__(self):
        return type(self), (), {"dropped": self.dropped}, None, iter(self.items())

    def copy(self):
        new = type(self)()
        new.update(self)
        new.dropped = dict(self.dropped)
        return new

    __copy__ = copy

    def clear(self) -> None:
        super().clear()
        self.dropped.clear()

    def drop(self, key: str, value: Any) -> None:
        """Keep only what the display needs: the mean."""
        earlier = self.pop(key, [])  # a batch with a single value may look like a number
        total = self.dropped.setdefault(key, None if "output" in key else [0.0, 0])
        if total is None:
            return
        for item in (*earlier, value):
            part = _sum_and_count(item)
            if part is None:
                try:
                    part = _sum_and_count(np.asarray(item))
                except (TypeError, ValueError, RuntimeError):
                    pass
            if part is None:
                self.dropped[key] = None
                return
            total[0] += part[0]
            total[1] += part[1]

    def _explain(self, key: Any) -> None:
        warnings.warn(
            f"The values of {key!r} were not kept, because this trainer has no metric_on_epoch_end that could use "
            "them. Define metric_on_epoch_end, or collect outputs with Trainer.inference.",
            stacklevel=3,
        )

    def __missing__(self, key):
        if key in self.dropped:
            self._explain(key)
            return []
        return super().__missing__(key)

    def get(self, key, default=None):
        if key in self.dropped and key not in self:
            self._explain(key)
        return super().get(key, default)


def size_of(value: Any) -> int:
    """Bytes of the data in a value."""
    if isinstance(value, torch.Tensor):
        return value.numel() * value.element_size()
    if isinstance(value, np.ndarray):
        return value.nbytes
    if isinstance(value, dict):
        return sum(map(size_of, value.values()))
    return sum(map(size_of, value)) if isinstance(value, (list, tuple)) else 0


def can_move(value: Any) -> bool:
    """Whether a file can hold the value, and give it back with the same type."""
    if type(value) is torch.Tensor:
        dense = value.layout is torch.strided and value.device.type == "cpu" and not value.is_quantized
        return dense and value.numel() > 1 and not value.requires_grad
    return type(value) is np.ndarray and value.size > 1 and not value.dtype.hasobject


def temporary_directory() -> Optional[str]:
    """A directory for temporary files on a disk. Some systems keep the usual one in main memory."""
    import psutil

    try:
        mounts = [(os.path.realpath(p.mountpoint), p.fstype) for p in psutil.disk_partitions(all=True)]
    except (OSError, RuntimeError):
        mounts = []
    for directory in (tempfile.gettempdir(), "/var/tmp"):
        if not os.path.isdir(directory) or not os.access(directory, os.W_OK):
            continue
        path = os.path.realpath(directory)
        above = [(len(m), kind) for m, kind in mounts if path == m or path.startswith(m.rstrip(os.sep) + os.sep)]
        if not above or max(above, key=lambda mount: mount[0])[1] not in ("tmpfs", "ramfs"):
            return directory
    return None


def release_memory() -> None:
    """Give freed memory back to the system. The allocator of Linux may keep it, scattered between small objects."""
    if sys.platform == "linux":
        try:
            ctypes.CDLL(None).malloc_trim(0)
        except (AttributeError, OSError):
            pass  # another C library


class OutputStore:
    """
    Moves the outputs of a pass from main memory to temporary files when they become many.

    The lists keep their tensors and arrays. These read from the file when they are used, and the system can take their
    memory back at any time. A file is deleted with its last tensor, also if the process is killed.
    """

    limit = 256 * 2**20  # bytes in main memory
    reserve = 2**30  # bytes that stay free on the disk

    def __init__(self):
        self.pending, self.size = [], 0
        self.kept: Dict[Any, list] = {}  # bytes that files can hold, other bytes, and count by mode and name
        self.written = 0
        self.position = (0, 0)  # batch and number of batches of the pass
        self._warned = False

    def __getstate__(self):
        return {}

    def __setstate__(self, state):
        self.__init__()

    def reset(self) -> None:
        self.pending, self.size, self.written = [], 0, 0

    def add(self, key: Any, values: list) -> bool:
        """Note the last value of a list. Return True if earlier values moved to a file."""
        value = values[-1]
        kept = self.kept.setdefault(key, [0, 0, 0])
        kept[2] += 1
        if not is_output(value):
            return False
        size = size_of(value)
        if not can_move(value):
            kept[1] += size
            return False
        kept[0] += size
        self.pending.append((values, len(values) - 1, value))
        self.size += size
        return self.size >= self.limit and self.move()

    def _warn(self, text: str) -> None:
        if not self._warned:
            self._warned = True
            warnings.warn(f"{text} Outputs are kept for metric_on_epoch_end. Return smaller values from the step.")

    def move(self) -> bool:
        """Write all pending values to one file, and replace them by what the file holds."""
        pending, size = self.pending, self.size
        self.pending, self.size = [], 0
        try:
            directory = temporary_directory()
            free = 0 if directory is None else shutil.disk_usage(directory).free - self.reserve
            if free < size:
                self._warn("There is no disk space for the outputs of this epoch, so they stay in main memory.")
                return False
            batch, count = self.position
            if batch and (self.written + size) * count / batch - self.written > free:
                self._warn(f"The outputs of this epoch will probably not fit on the disk of {directory}.")
            content, places = self._write(directory, pending)
        except OSError as error:
            self._warn(f"The outputs of this epoch stay in main memory, because a file failed: {error}.")
            return False
        self.written += size
        for (values, index, value), place in zip(pending, places):
            if index < len(values) and values[index] is value:  # unless the user changed the list
                module = torch if isinstance(value, torch.Tensor) else np
                count = value.numel() if module is torch else value.size
                values[index] = module.frombuffer(content, dtype=value.dtype, count=count, offset=place).reshape(
                    value.shape
                )
        pending.clear()
        value = None
        release_memory()
        return True

    @staticmethod
    def _write(directory: str, pending: list) -> Tuple[mmap.mmap, list]:
        places = []
        # The system deletes the file as soon as nothing refers to it.
        with tempfile.TemporaryFile(dir=directory, prefix="zae-") as file:
            for _, _, value in pending:
                file.write(b"\0" * (-file.tell() % 64))
                places.append(file.tell())
                if isinstance(value, torch.Tensor):
                    value = value.resolve_conj().resolve_neg().contiguous().reshape(-1).view(torch.uint8).numpy()
                file.write(memoryview(np.ascontiguousarray(value).reshape(-1).view(np.uint8)))
            file.flush()
            # Changes by the user stay in memory.
            return mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_COPY), places
