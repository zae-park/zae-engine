"""Process launch, data sharding and coordination used by MultiGPUAddon."""

import atexit
import copy
import functools
import multiprocessing
import os
import random
import sys
import tempfile
import threading
import time
import traceback
from datetime import timedelta
from multiprocessing import connection
from typing import Any, Callable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.utils import data as td

# What a process has at a batch boundary.
END, PENDING, EMPTY, BATCH = range(4)
SETTLE = 3.0  # seconds that a rank gets to end after another one reported an error, to find out which was first
GRACE = 15.0  # seconds that other processes get to clean up after one failed
STUCK = 5.0  # seconds after which a process still waiting for the failed one is cleaned up by its watcher


class Coordinator:
    """Exchange of small CPU messages between the processes of one run. Every method but on_main is collective."""

    def __init__(
        self, rank: int, world_size: int, timeout: timedelta, poll: Callable[[], Optional[str]] = lambda: None
    ):
        self.rank, self.world_size, self.poll = rank, world_size, poll
        self.group = self._message_group(timeout)

    _groups: dict = {}

    @classmethod
    def _message_group(cls, timeout):
        """A group separate from the one for gradients, and on CPU, so that messages never wait for the GPU."""
        default = dist.group.WORLD
        if default not in cls._groups:
            cls._groups.clear()
            cls._groups[default] = dist.new_group(backend="gloo", timeout=timeout)
        return cls._groups[default]

    def all_gather(self, value: Any) -> list:
        values = [None] * self.world_size
        dist.all_gather_object(values, value, group=self.group)
        return values

    def gather(self, value: Any) -> Optional[list]:
        """Collect values on rank 0. Other ranks get None."""
        values = [None] * self.world_size if self.rank == 0 else None
        dist.gather_object(value, values, dst=0, group=self.group)
        return values

    def mean(self, value: float) -> float:
        total = torch.tensor(value, dtype=torch.float64)
        dist.all_reduce(total, group=self.group)
        return float(total) / self.world_size

    def broadcast(self, value: Any = None) -> Any:
        """Return the value of rank 0 on every rank."""
        values = [value]
        dist.broadcast_object_list(values, src=0, group=self.group)
        return values[0]

    def on_main(self, action: Callable[[], Any]) -> None:
        """Run an action on rank 0 only, and fail on every rank if it fails."""
        error = None
        if self.rank == 0:
            try:
                action()
            except Exception as e:
                error = e
        message = self.broadcast(None if error is None else f"{type(error).__name__}: {error}")
        if error is not None:
            raise error
        if message is not None:
            raise RuntimeError(f"Rank 0 failed: {message}")

    def exchange(self, status: int, state) -> Tuple[List[int], bool]:
        """Return the status of every rank, and whether any rank reported a stop. Its reason then holds for all."""
        if self.rank == 0:
            reason = self.poll()
            if reason is not None:
                state.request_stop(reason)
        mine = torch.tensor([status, int(state.stop_reason is not None)])
        others = [torch.zeros_like(mine) for _ in range(self.world_size)]
        dist.all_gather(others, mine, group=self.group)
        stopped = any(int(flag) for _, flag in others)
        if stopped:
            # A signal may arrive on this rank after its flag was sent. It then waits for the next exchange.
            reasons = self.all_gather(state.stop_reason if int(mine[1]) else None)
            state.stop_reason = next(reason for reason in reasons if reason is not None)
        return [int(value) for value, _ in others], stopped


class ShardSampler(td.Sampler):
    """
    Indices of one rank.

    With even=True, for training, every rank gets the same number of samples. A few samples are repeated if
    the data cannot be divided. Batch k of all ranks together equals batch k of one process with a batch
    size multiplied by the number of ranks.

    With even=False, for evaluation, whole batches are dealt out in turn, and no sample is repeated or lost.
    """

    def __init__(
        self, size: int, batch_size: int, rank: int, world_size: int, shuffle: bool, drop_last: bool, even: bool
    ):
        self.size, self.batch_size, self.rank, self.world_size = size, batch_size, rank, world_size
        self.shuffle, self.drop_last, self.even = shuffle, drop_last, even
        self.seed = 0  # shared by all ranks and renewed for every pass

    def __iter__(self):
        if self.shuffle:
            indices = torch.randperm(self.size, generator=torch.Generator().manual_seed(self.seed)).tolist()
        else:
            indices = list(range(self.size))
        if self.even:
            while indices and len(indices) % self.world_size:
                indices += indices[: self.world_size - len(indices) % self.world_size]
            return iter(indices[self.rank :: self.world_size])
        if self.drop_last:
            del indices[self.size - self.size % self.batch_size :]
        step = self.batch_size * self.world_size
        starts = range(self.rank * self.batch_size, len(indices), step)
        return iter([i for start in starts for i in indices[start : start + self.batch_size]])

    def __len__(self) -> int:
        if self.even:
            return -(-self.size // self.world_size)
        size = self.size - self.size % self.batch_size if self.drop_last else self.size
        full, rest = divmod(size, self.batch_size * self.world_size)
        return full * self.batch_size + min(max(rest - self.rank * self.batch_size, 0), self.batch_size)


def check_loader(loader, name: str, position: Optional[Tuple[int, int]] = None) -> None:
    """
    Reject loaders that cannot be divided without changing what they return.

    position is (rank, number of processes) in a process that the user started. A DistributedSampler has to match it.
    Processes started by run correct the sampler themselves.
    """
    if isinstance(loader, td.DataLoader) and isinstance(loader.sampler, td.DistributedSampler):
        sampler = loader.sampler
        if position is None and type(sampler) is not td.DistributedSampler:
            raise ValueError(
                f"MultiGPUAddon cannot give every process its part of the {type(sampler).__qualname__} of {name}. "
                "Start the script with torchrun."
            )
        if position is not None and (sampler.rank, sampler.num_replicas) != position:
            raise ValueError(
                f"The DistributedSampler of {name} is for rank {sampler.rank} of {sampler.num_replicas}, "
                f"but this process has rank {position[0]} of {position[1]}."
            )
        return
    advice = "Use a DataLoader with a torch.utils.data.DistributedSampler to divide the data yourself."
    if type(loader) is not td.DataLoader:
        raise ValueError(f"MultiGPUAddon cannot divide {name} of type {type(loader).__qualname__}. {advice}")
    if isinstance(loader.dataset, td.IterableDataset):
        raise ValueError(f"MultiGPUAddon cannot divide the IterableDataset of {name}.")
    if loader.batch_size is None or type(loader.batch_sampler) is not td.BatchSampler:
        raise ValueError(f"MultiGPUAddon cannot divide {name} with a custom batch sampler or no batches. {advice}")
    sampler = loader.sampler
    plain_random = type(sampler) is td.RandomSampler and not sampler.replacement
    if type(sampler) is not td.SequentialSampler and not (plain_random and sampler.num_samples == len(loader.dataset)):
        raise ValueError(f"MultiGPUAddon cannot divide {name} with a custom sampler. {advice}")


def shard_loader(loader: td.DataLoader, rank: int, world_size: int, even: bool) -> td.DataLoader:
    """Return a loader with the batches of one rank and otherwise the same options."""
    if isinstance(loader.sampler, td.DistributedSampler):
        given = loader.sampler
        if (given.rank, given.num_replicas) != (rank, world_size):
            # It was made in the starting process. The batch sampler refers to the same object, so change it in place.
            given.__init__(given.dataset, world_size, rank, given.shuffle, given.seed, given.drop_last)
        return loader
    shuffle = isinstance(loader.sampler, td.RandomSampler)
    sampler = ShardSampler(len(loader.dataset), loader.batch_size, rank, world_size, shuffle, loader.drop_last, even)
    sampler.source = loader.sampler.generator if shuffle else None
    options = (
        "num_workers",
        "collate_fn",
        "pin_memory",
        "timeout",
        "worker_init_fn",
        "multiprocessing_context",
        "generator",
        "prefetch_factor",
        "persistent_workers",
        "pin_memory_device",
        "in_order",
    )
    return td.DataLoader(
        loader.dataset,
        batch_size=loader.batch_size,
        drop_last=loader.drop_last,
        sampler=sampler,
        **{name: getattr(loader, name) for name in options if hasattr(loader, name)},
    )


def without_workers(loader):
    """Copy a loader without its running persistent workers, which cannot be sent to another process."""
    if getattr(loader, "_iterator", None) is None:
        return loader
    loader = copy.copy(loader)
    loader._iterator = None
    return loader


def generators(*loaders) -> list:
    """The random generators that the user gave to loaders or their samplers."""
    found = [getattr(owner, "generator", None) for loader in loaders for owner in (loader, loader and loader.sampler)]
    return [generator for generator in found if generator is not None]


def renew_order(loader, coordinator: Coordinator, epoch: int) -> None:
    """Choose the order of the next pass. Like RandomSampler, it follows the random state of rank 0."""
    sampler = getattr(loader, "sampler", None)
    if isinstance(sampler, ShardSampler) and sampler.shuffle:
        sampler.seed = coordinator.broadcast(draw_seed(sampler.source))
    elif isinstance(sampler, td.DistributedSampler):
        sampler.set_epoch(epoch)


def draw_seed(generator=None) -> int:
    return int(torch.empty((), dtype=torch.int64).random_(generator=generator))


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)  # also seeds CUDA


def gloo_crashes(device: torch.device, backend: str) -> bool:
    """
    Whether summing tensors on this device ends the process.

    all_reduce of CUDA tensors with Gloo is an access violation in PyTorch 2.13 for Windows. NCCL does not exist there.
    """
    return sys.platform == "win32" and device.type == "cuda" and "gloo" in backend


def check_reducible(model: torch.nn.Module, ddp_options: dict) -> None:
    """Reject what sums CUDA tensors outside of the gradients, where reduce_on_cpu cannot help."""
    used = [name for name in ("find_unused_parameters", "static_graph") if ddp_options.get(name)]
    if any(isinstance(module, torch.nn.SyncBatchNorm) for module in model.modules()):
        used.append("SyncBatchNorm")
    if used:
        raise ValueError(f"{' and '.join(used)} would crash PyTorch on Windows with CUDA. Use Linux instead.")


def reduce_on_cpu(world_size: int, bucket) -> torch.futures.Future[torch.Tensor]:
    """Communication hook of DDP that averages gradients in CPU memory."""
    gradient = bucket.buffer()
    total = gradient.cpu()
    dist.all_reduce(total)
    gradient.copy_(total.div_(world_size))
    future = torch.futures.Future()
    future.set_result(gradient)
    return future


def optimizer_extras(optimizer) -> dict:
    """Hooks and attributes of an optimizer that pickling drops."""
    if optimizer is None or type(optimizer).__getstate__ is not torch.optim.Optimizer.__getstate__:
        return {}
    known = ("defaults", "state", "param_groups", "step", "_opt_called")
    return {name: value for name, value in vars(optimizer).items() if name not in known}


def track_updates(optimizer) -> None:
    """Restore the wrapper of step that a scheduler installed, which pickling drops. Schedulers warn without it."""
    step = optimizer.step

    @functools.wraps(step)
    def tracked(*args, **kwargs):
        optimizer._opt_called = True
        return step(*args, **kwargs)

    tracked._wrapped_by_lr_sched = True
    optimizer.step = tracked


# Launching


def _importable(cls: type) -> bool:
    value = sys.modules.get(cls.__module__)
    for name in cls.__qualname__.split("."):
        value = getattr(value, name, None)
    return value is cls


def class_recipe(cls: type) -> Tuple[type, list]:
    """Split a class made by add_on into an importable class and the add-ons to apply to it."""
    add_ons = []
    while not _importable(cls):
        if "_addon_origin" not in vars(cls):
            raise TypeError(
                f"{cls.__qualname__} cannot be sent to new processes. Define it at the top level of a module, "
                "or start the script with torchrun."
            )
        cls, add_on = vars(cls)["_addon_origin"]
        add_ons.insert(0, add_on)
    if cls.__module__ == "__main__" and not hasattr(sys.modules["__main__"], "__file__"):
        raise TypeError(f"{cls.__qualname__} is defined interactively. Move it to a file to use several processes.")
    return cls, add_ons


def build_class(recipe) -> type:
    cls, add_ons = recipe
    for add_on in add_ons:
        cls = cls.add_on(add_on)
    return cls


class Launch:
    """Files and flags shared by the starting process and its workers."""

    def __init__(self, directory: str, devices: Sequence[torch.device], stop, failed):
        self.directory, self.devices, self.stop, self.failed = directory, devices, stop, failed

    def path(self, name: str) -> str:
        return os.path.join(self.directory, name)

    def failure(self, rank: int) -> Optional[Tuple[float, int, str]]:
        """Time, rank and traceback of an error on this rank."""
        if not os.path.exists(self.path(f"error{rank}")):
            return None
        with open(self.path(f"error{rank}"), encoding="utf-8") as stream:
            failed_at, _, text = stream.read().partition("\n")
        return float(failed_at), rank, text

    def report_failure(self, rank: int) -> None:
        """Write the current exception."""
        text = f"{time.time()!r}\n{traceback.format_exc()}"
        with open(self.path(f"unfinished{rank}"), "w", encoding="utf-8") as stream:
            stream.write(text)
        os.replace(self.path(f"unfinished{rank}"), self.path(f"error{rank}"))

    def request_stop(self, reason: str) -> None:
        with open(self.path("reason"), "w", encoding="utf-8") as stream:
            stream.write(reason)
        self.stop.value = 1

    def poll(self) -> Optional[str]:
        if not self.stop.value:
            return None
        with open(self.path("reason"), encoding="utf-8") as stream:
            return stream.read()


def _watch(launch: Launch, trainer) -> None:
    """End this process with the one that started it, and end the add-ons if another rank failed."""
    parent = multiprocessing.parent_process()
    while parent.is_alive() and not launch.failed.value:
        parent.join(0.5)
    if launch.failed.value:
        # The communication library does not always notice a lost rank. Python cannot interrupt such a call.
        parent.join(STUCK)
        state = trainer._run_state
        if state is not None and state.abandon(RuntimeError("Another rank failed while this one waited for it.")):
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(1)
    parent.join()
    os._exit(1)


def restore_to(device: torch.device) -> Callable:
    """Location for torch.load that moves everything from CUDA to the given device, and keeps the rest on CPU."""
    return lambda storage, location: torch.serialization.default_restore_location(
        storage, str(device) if location.startswith("cuda") else "cpu"
    )


def _worker(rank: int, launch: Launch) -> None:
    code = 1
    try:
        device = launch.devices[rank]
        if device.type == "cuda":
            torch.cuda.set_device(device)
        # Written by the starting process into a private directory.
        payload = torch.load(launch.path("payload"), map_location=restore_to(device), weights_only=False)
        cls = build_class(payload["recipe"])
        trainer = cls.__new__(cls)
        trainer.__dict__.update(payload["state"])
        threading.Thread(target=_watch, args=(launch, trainer), daemon=True).start()
        result = trainer._run_worker(rank, launch, *payload["args"], **payload["kwargs"])
        if rank == 0:
            torch.save(result, launch.path("result"))
        code = 0
    except BaseException:
        launch.report_failure(rank)
    finally:
        # Threads of the communication library can abort the interpreter while it shuts down, after the work is
        # done. Run the exit functions and leave without that phase.
        atexit._run_exitfuncs()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)


def launch_workers(payload: dict, devices: Sequence[torch.device], state) -> Optional[dict]:
    """
    Run one process per rank and return the result of rank 0.

    Returns None if a stop was requested before training began. If a rank fails, the others get a short
    time to clean up, and the first failure is raised.
    """
    context = mp.get_context("spawn")
    with tempfile.TemporaryDirectory(prefix="zae-", ignore_cleanup_errors=True) as directory:
        launch = Launch(directory, devices, context.RawValue("i", 0), context.RawValue("i", 0))
        try:
            torch.save(payload, launch.path("payload"))
        except Exception as e:
            raise TypeError(
                f"The trainer or a loader cannot be sent to new processes: {e} "
                "Use objects defined at the top level of a module, or start the script with torchrun."
            ) from e
        processes = []
        try:
            for rank in range(len(devices)):
                process = context.Process(target=_worker, args=(rank, launch))
                process.start()
                processes.append(process)
            _wait(processes, launch, state)
        except BaseException:
            launch.failed.value = 1
            _finish(processes, GRACE)
            raise
        silent = _silent(processes, launch)
        if all(process.exitcode == 0 for process in processes):
            return torch.load(launch.path("result"), map_location="cpu", weights_only=False)
        launch.failed.value = 1
        _finish(processes, GRACE)
        if state.stop_reason is not None and not os.path.exists(launch.path("started")):
            return None
        raise _first_error(processes, launch, silent)


def _wait(processes: Sequence, launch: Launch, state) -> None:
    """Wait until all workers ended or one failed, and forward a stop request."""
    while True:
        alive = [process.sentinel for process in processes if process.exitcode is None]
        if not alive or any(process.exitcode for process in processes):
            return
        if any(launch.failure(rank) for rank in range(len(processes))):
            return  # a failed process may need long to end
        try:
            connection.wait(alive, timeout=0.2)
        except InterruptedError:
            pass  # Ctrl+C on Windows, after its handler ran
        if state.stop_reason is not None and not launch.stop.value:
            launch.request_stop(state.stop_reason)


def _silent(processes: Sequence, launch: Launch) -> List[int]:
    """
    Ranks that ended without an exception.

    The others often report the lost connection before the system has removed the process that caused it.
    """
    deadline = time.monotonic() + SETTLE
    while True:
        silent = [rank for rank, p in enumerate(processes) if p.exitcode and launch.failure(rank) is None]
        waiting = [p.sentinel for rank, p in enumerate(processes) if p.exitcode is None and not launch.failure(rank)]
        remaining = deadline - time.monotonic()
        if silent or not waiting or remaining <= 0:
            return silent
        connection.wait(waiting, timeout=min(0.2, remaining))


def _finish(processes: Sequence, grace: float) -> None:
    """Give workers time to end on their own, then end them."""
    deadline = time.monotonic() + grace
    for process in processes:
        process.join(max(0.0, deadline - time.monotonic()))
    for end in ("terminate", "kill"):
        running = [process for process in processes if process.is_alive()]
        for process in running:
            getattr(process, end)()
        for process in running:
            process.join(5)


def _first_error(processes: Sequence, launch: Launch, silent: List[int]) -> Exception:
    """The earliest failure. Later ones usually only report the lost connection."""
    reported = min(filter(None, map(launch.failure, range(len(processes)))), default=None)
    if silent:  # ended without an exception, for example killed by the system
        rank, code = silent[0], processes[silent[0]].exitcode
        message = f"Rank {rank} ended with exit code {code}"
        if reported:
            message += f"\nRank {reported[1]} failed:\n{reported[2]}"
        return mp.ProcessExitedException(message, rank, processes[rank].pid, code)
    _, rank, text = reported
    return mp.ProcessRaisedException(f"Rank {rank} failed:\n{text}", rank, processes[rank].pid)
