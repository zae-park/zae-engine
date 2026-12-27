"""Serialization helpers for resumable checkpoints. Only data types that weights-only loading accepts are written."""

import os
import random
import uuid
import warnings
from collections import Counter, OrderedDict
from contextlib import contextmanager
from typing import Any, Dict, Sequence

import numpy as np
import torch

FORMAT = "zae-engine.checkpoint"
VERSION = 2
FIELDS = {"model", "optimizer", "scheduler", "scaler", "progress", "best_loss", "rng", "rank_rng", "addons", "meta"}


class CheckpointError(ValueError):
    """Raised when a checkpoint cannot be read or does not fit the trainer."""


@contextmanager
def atomic_path(filename):
    """Yield a temporary path in the same directory that replaces filename only after a complete write."""
    filename = os.path.realpath(filename)  # replaces the target of a link, not the link
    temporary = f"{filename}.{uuid.uuid4().hex}.tmp"
    try:
        yield temporary
        with open(temporary, "rb+") as stream:
            os.fsync(stream.fileno())
        os.replace(temporary, filename)
    except BaseException:
        if os.path.exists(temporary):
            os.remove(temporary)
        raise


def snapshot(value: Any, path: str = "state") -> Any:
    """Copy a state to CPU, rejecting objects that weights-only loading would refuse later."""
    if value is None or type(value) in (bool, int, float, complex, str, bytes):
        return value
    if isinstance(value, torch.Tensor):
        return value.detach().to("cpu", copy=True)
    if isinstance(value, np.generic):
        return snapshot(value.item(), path)
    if type(value) in (list, tuple):
        return type(value)(snapshot(v, f"{path}[{i}]") for i, v in enumerate(value))
    if isinstance(value, dict):
        items = [(snapshot(k, f"{path} key"), snapshot(v, f"{path}[{k!r}]")) for k, v in value.items()]
        result = type(value)(dict(items)) if type(value) in (OrderedDict, Counter) else dict(items)
        if hasattr(value, "_metadata"):  # module versions in nn.Module.state_dict()
            result._metadata = value._metadata
        return result
    raise TypeError(f"{path} contains {type(value).__qualname__}. Use tensors, numbers, strings, lists and dicts.")


def rng_state(devices: Sequence[torch.device]) -> Dict[str, Any]:
    """Collect the global random states of Python, NumPy and Torch, and those of the given CUDA devices."""
    numpy_state = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": [numpy_state[0], torch.from_numpy(numpy_state[1].astype(np.int64)), *numpy_state[2:]],
        "torch": torch.get_rng_state(),
        "cuda": [torch.cuda.get_rng_state(device) for device in devices if device.type == "cuda"],
    }


def set_rng_state(state: Dict[str, Any], devices: Sequence[torch.device]) -> None:
    """Restore the result of rng_state."""
    name, keys, *rest = state["numpy"]
    random.setstate(state["python"])
    np.random.set_state((name, keys.numpy().astype(np.uint32), *rest))
    torch.set_rng_state(state["torch"])
    devices = [device for device in devices if device.type == "cuda"]
    if len(devices) != len(state["cuda"]):
        warnings.warn(
            f"The checkpoint has random states of {len(state['cuda'])} CUDA devices, but the trainer uses "
            f"{len(devices)}. They were not restored, so random operations on CUDA will differ."
        )
        return
    for device, value in zip(devices, state["cuda"]):
        torch.cuda.set_rng_state(value, device)


def write_checkpoint(state: Dict[str, Any], filename) -> None:
    """Write a complete checkpoint or keep the previous file."""
    with atomic_path(filename) as temporary:
        torch.save({"format": FORMAT, "version": VERSION, **state}, temporary)


def read_checkpoint(filename) -> Dict[str, Any]:
    """Read a checkpoint with weights-only loading and check its schema."""
    with open(filename, "rb") as stream:
        try:
            state = torch.load(stream, map_location="cpu", weights_only=True)
        except Exception as e:
            raise CheckpointError(f"{filename!s} is damaged or is not a checkpoint written by save_checkpoint.") from e
    if not isinstance(state, dict) or state.get("format") != FORMAT:
        raise CheckpointError(f"{filename!s} is not a checkpoint written by save_checkpoint.")
    if state.get("version") == 1:
        state = {**state, "version": VERSION, "rank_rng": []}  # written before distributed training was supported
    if state.get("version") != VERSION:
        raise CheckpointError(
            f"{filename!s} has checkpoint version {state.get('version')!r}, but this release reads {VERSION}."
        )
    missing = FIELDS - state.keys()
    if missing:
        raise CheckpointError(f"{filename!s} lacks {sorted(missing)}.")
    types = {"model": dict, "meta": dict, "addons": dict, "rng": dict, "progress": dict, "rank_rng": list}
    wrong = sorted(name for name, kind in types.items() if not isinstance(state[name], kind))
    if wrong or not all(isinstance(rng, dict) for rng in state["rank_rng"]):
        raise CheckpointError(f"{filename!s} has invalid contents in {wrong or ['rank_rng']}.")
    return {name: state[name] for name in FIELDS}
