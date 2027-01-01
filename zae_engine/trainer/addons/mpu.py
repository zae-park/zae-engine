import atexit
import os
import time
import warnings
from contextlib import contextmanager
from datetime import timedelta
from typing import Any, Dict, Optional, Sequence, Type

import torch
import torch.distributed as dist
import torch.utils.data as td
from torch.nn.parallel import DistributedDataParallel as DDP

from .. import _distributed as distributed
from .._checkpoint import rng_state, set_rng_state, snapshot
from .._lifecycle import AddOnSpec, RunState
from .core import AddOnBase
from .signal_handler import SignalHandlerAddon
from .._trainer import T

_EXIT_ACTIONS = set()


def _at_exit(action) -> None:
    """Register a function once. Those that were registered later run first."""
    if action not in _EXIT_ACTIONS:
        _EXIT_ACTIONS.add(action)
        atexit.register(action)


def _wait_for_gloo() -> None:
    # A thread of Gloo may still release the tensors of the last operation, for which it needs the interpreter. Without
    # this pause, Python could end first, and the process would abort after a complete run.
    time.sleep(0.1)


def _close_process_group() -> None:
    if dist.is_initialized():
        dist.destroy_process_group()


class MultiGPUAddon(AddOnBase):
    """
    Add-on for training with one process per device, using Distributed Data Parallel (DDP) or FSDP2.

    There are two ways to start the processes.

    - Pass several devices. run starts one process per device and copies the result back into this trainer.
    - Start the script with torchrun. Every process then uses the device of its local rank.

    Parameters
    ----------
    init_method : str, optional
        Address for the first contact between processes started by run, such as 'tcp://localhost:12355'.
        PyTorch then listens on this port on all network interfaces, even with localhost, so only use it in a
        trusted network. The default uses a temporary file instead. torchrun ignores init_method.
    backend : str, optional
        Backend for gradients. The default is 'nccl' for CUDA where available, otherwise 'gloo'.
        An explicit 'gloo' lets several processes share one CUDA device, which is only useful for tests.
    timeout : float, optional
        Seconds that a process waits for the others before it fails. Default is 1800.
    ddp_options : dict, optional
        Further arguments of DistributedDataParallel, such as find_unused_parameters.
    strategy : str, optional
        'ddp', the default, keeps the whole model on every device. 'fsdp' divides parameters, gradients and optimizer
        states between the devices, for models that do not fit on one. Results are the same up to rounding.
    fsdp_layers : sequence of module classes, optional
        Only for 'fsdp'. Layers that are loaded onto the device one after another, such as
        ``[torch.nn.TransformerEncoderLayer]``. Their forward method has to be called as ``layer(x)``. The default is
        every element of a ModuleList or Sequential that contains further modules.
    fsdp_options : dict, optional
        Further arguments of torch.distributed.fsdp.fully_shard, such as reshard_after_forward.

    Notes
    -----
    - The batch size counts per process. Two processes with batch size 16 make the same updates as one
      process with batch size 32, if the loss is a mean and the model has no batch-dependent layers.
    - Training data is divided evenly. A few samples are repeated if it cannot be divided. Validation and test
      batches are dealt out without repetition.
    - After each pass, rank 0 collects the logs of all ranks and calls metric_on_epoch_end. All ranks then
      use its metrics and loss. Batch events of add-ons see the values of their own rank.
    - Within a run, trainer.model is the DDP wrapper while training. Call self.model(x) in train_step, and
      reach attributes of your model through self.model.module.
    - Processes started by run need classes and functions defined at the top level of a module, and a script
      with ``if __name__ == "__main__":``. Attributes that a step sets on the trainer are not copied back.
    - If training fails in processes started by run, this trainer keeps its state from before the run.
    - On Windows, gradients of CUDA models are averaged in CPU memory, because PyTorch crashes otherwise. This is
      slower, and find_unused_parameters, static_graph and SyncBatchNorm are rejected there.
    - A model from torch.compile works. One compiled in place with model.compile() only stays compiled with
      torchrun, because PyTorch does not send the result to processes started by run.
    - A single device runs in this process.
    - With 'fsdp', trainer.model is a copy of your model while training, without a wrapper. Its state_dict and
      parameters show the part of this process. Call self.model(x) in the steps, not other methods of the model.
    - With 'fsdp', the trainer keeps the whole model and optimizer state in the CPU memory of every process, also after
      training. inference then runs on the CPU. Use run in test mode to evaluate on all devices.
    - With 'fsdp', save_model and other methods that write files have to be called on every process during a run.
      Models from torch.compile train without compilation. CUDA needs NCCL, which does not exist on Windows.

    Examples
    --------
    As a script, because every process imports the file again:

    >>> import torch  # doctest: +SKIP
    >>> from my_project import Task, model, train_loader  # doctest: +SKIP
    >>> from zae_engine.trainer.addons import MultiGPUAddon  # doctest: +SKIP
    >>> if __name__ == "__main__":  # doctest: +SKIP
    ...     devices = [torch.device("cuda:0"), torch.device("cuda:1")]
    ...     optimizer = torch.optim.Adam(model.parameters())
    ...     trainer = Task.add_on(MultiGPUAddon)(model, devices, "train", optimizer)
    ...     trainer.run(n_epoch=10, loader=train_loader)
    ...
    """

    addon_spec = AddOnSpec("zae.multi_gpu", exclusive={"execution_strategy"})

    @classmethod
    def apply(cls, base_cls: Type[T]) -> Type[T]:
        class MultiGPUTrainer(base_cls):
            _several_processes = True

            def __init__(
                self,
                model,
                device,
                *args,
                init_method: Optional[str] = None,
                backend: Optional[str] = None,
                timeout: float = 1800.0,
                ddp_options: Optional[Dict[str, Any]] = None,
                strategy: str = "ddp",
                fsdp_layers: Optional[Sequence[Type[torch.nn.Module]]] = None,
                fsdp_options: Optional[Dict[str, Any]] = None,
                **kwargs,
            ):
                if strategy not in ("ddp", "fsdp"):
                    raise ValueError(f"strategy must be 'ddp' or 'fsdp', got {strategy!r}.")
                if ddp_options if strategy == "fsdp" else fsdp_layers or fsdp_options:
                    raise ValueError(f"These options do not belong to strategy={strategy!r}.")
                self.strategy, self.fsdp_options = strategy, dict(fsdp_options or {})
                self.fsdp_layers = None if fsdp_layers is None else tuple(fsdp_layers)
                self.init_method, self.backend = init_method, backend
                self.timeout, self.ddp_options = timeout, dict(ddp_options or {})
                if timeout <= 0:
                    raise ValueError("timeout must be positive.")
                devices = list(device) if isinstance(device, (list, tuple)) else [device]
                devices = [torch.device(d) for d in devices]
                cuda = [d for d in devices if d.type == "cuda"]
                repeated = len({d.index for d in cuda}) != len(cuda)
                if len(devices) > 1 and (repeated and backend != "gloo" or None in [d.index for d in cuda]):
                    raise ValueError(f"Every process needs its own CUDA device, got {[str(d) for d in devices]}.")
                if self._launched():
                    devices = [self._local_device(devices)]
                self._divides_model = strategy == "fsdp" and (len(devices) > 1 or self._launched())
                self._shards = None
                super().__init__(model, devices if len(devices) > 1 else devices[0], *args, **kwargs)

            def _to_device(self, *args, **kwargs):
                if not self._divides_model or self._distributed is not None:
                    return super()._to_device(*args, **kwargs)
                # The whole model may not fit on a device.
                device, self.device = self.device, [torch.device("cpu")] * len(self.device)
                try:
                    return super()._to_device(*args, **kwargs)
                finally:
                    self.device = device

            @contextmanager
            def _whole_state(self, optimizer: bool = True):
                shards = self._shards
                if shards is None:
                    yield
                    return
                with shards.whole(optimizer):
                    current, self.model = self.model, shards.original
                    try:
                        yield
                    finally:
                        self.model = current

            @staticmethod
            def _launched() -> bool:
                """Whether torchrun or the user already started one process per rank."""
                if dist.is_available() and dist.is_initialized():
                    return dist.get_world_size() > 1
                names = ("RANK", "WORLD_SIZE", "LOCAL_RANK", "MASTER_ADDR", "MASTER_PORT")
                return all(name in os.environ for name in names) and int(os.environ["WORLD_SIZE"]) > 1

            def _writes_files(self) -> bool:
                if not self._launched():
                    return True
                return (dist.get_rank() if dist.is_initialized() else int(os.environ["RANK"])) == 0

            @staticmethod
            def _local_device(devices) -> torch.device:
                if len(devices) == 1 and (devices[0].type != "cuda" or devices[0].index is not None):
                    return devices[0]
                if "LOCAL_RANK" not in os.environ:
                    raise ValueError("Pass the device of this process, or set LOCAL_RANK.")
                local = int(os.environ["LOCAL_RANK"])
                if len(devices) == 1:
                    return torch.device("cuda", local)
                if local >= len(devices):
                    raise ValueError(f"There is no device for local rank {local} in {[str(d) for d in devices]}.")
                return devices[local]

            def run(self, n_epoch, loader: td.DataLoader, valid_loader: Optional[td.DataLoader] = None, **kwargs):
                launched = self._launched()
                if self._distributed is not None or not (launched or len(self.device) > 1):
                    return super().run(n_epoch, loader, valid_loader, **kwargs)
                position = None
                if launched:
                    self._join_processes()
                    position = dist.get_rank(), dist.get_world_size()
                distributed.check_loader(loader, "loader", position)
                if valid_loader is not None:
                    distributed.check_loader(valid_loader, "valid_loader", position)
                self._check_optimizer()
                if launched:
                    self._train_together(n_epoch, loader, valid_loader, **kwargs)
                else:
                    self._run_spawned(n_epoch, loader, valid_loader, **kwargs)

            def _check_optimizer(self) -> None:
                if self.mode != "train":
                    return
                owned = {id(p) for p in self.model.parameters()}
                used = [p for group in self.optimizer.param_groups for p in group["params"]]
                if any(id(p) not in owned for p in used):
                    raise ValueError("The optimizer has parameters that do not belong to the model.")

            # Processes started by run

            def _run_spawned(self, n_epoch, loader, valid_loader, **kwargs) -> None:
                if self._run_state is not None:
                    raise RuntimeError("Trainer.run cannot be nested with MultiGPUAddon.")
                if any(module._compiled_call_impl is not None for module in self.model.modules()):
                    warnings.warn(
                        "The model trains without compilation, because PyTorch does not send the result of "
                        "model.compile() to other processes. Use torch.compile(model), or start the script with torchrun."
                    )
                kept = ("_run_state", "_stop_reason", "loader", "valid_loader")
                state = {k: v for k, v in self.__dict__.items() if k not in kept}
                payload = {
                    "recipe": distributed.class_recipe(type(self)),
                    "state": state,
                    "args": (n_epoch, distributed.without_workers(loader), distributed.without_workers(valid_loader)),
                    "kwargs": kwargs,
                }
                state["_optimizer_extras"] = distributed.optimizer_extras(self.optimizer)
                state["_start_rng"] = rng_state(self._first_device())
                self._run_state = RunState(self, ())
                handlers = [a for _, a in self._lifecycle_addons if isinstance(a, SignalHandlerAddon)]
                try:
                    for handler in handlers:
                        handler.install(self.request_stop)
                    result = distributed.launch_workers(payload, self.device, self._run_state)
                    self.loader, self.valid_loader = loader, valid_loader
                    self._stop_reason = None
                    if result is not None:
                        self._take_result(result)
                        for generator, value in zip(distributed.generators(loader, valid_loader), result["generators"]):
                            generator.set_state(value)
                        self._stop_reason = result["stop_reason"]
                    # A signal may have arrived after the processes finished training.
                    self._stop_reason = self._stop_reason or self._run_state.stop_reason
                finally:
                    for handler in handlers:
                        handler.cleanup(self, None)
                    self._run_state = None

            def _first_device(self) -> list:
                return [torch.device(self.device[0])]

            def _run_worker(self, rank, launch, n_epoch, loader, valid_loader, **kwargs) -> Optional[dict]:
                """Entry point of a process started by run."""
                device = torch.device(self.device[rank])
                devices, self.device = self.device, [device]
                if not self._divides_model:
                    self.model.to(device)
                if self.optimizer is not None:
                    vars(self.optimizer).update(self.__dict__.pop("_optimizer_extras"))
                    self.optimizer.load_state_dict(self.optimizer.state_dict())  # moves its state to the device
                if self.scheduler is not None:
                    distributed.track_updates(self.optimizer)
                start_rng = self.__dict__.pop("_start_rng")
                if rank == 0:
                    set_rng_state(start_rng, [device])
                rendezvous = {"init_method": self.init_method}
                if self.init_method is None:
                    rendezvous = {"store": dist.FileStore(launch.path("store"), len(devices))}
                self._init_process_group(rank=rank, world_size=len(devices), **rendezvous)
                self._train_together(n_epoch, loader, valid_loader, launch=launch, **kwargs)
                result = self._make_result() if rank == 0 else None
                if result is not None:
                    result["generators"] = [g.get_state() for g in distributed.generators(loader, valid_loader)]
                # Not after an error, which has to be reported first. Closing the group could wait for other ranks.
                dist.destroy_process_group()
                return result

            _copied = (
                "loss_buffer",
                "weight_buffer",
                "log_train",
                "log_test",
                "train_metrics",
                "test_metrics",
                "loss_history_train",
                "loss_history_test",
                "mode",
                "_other_rng",
                "_partial_epoch",
            )

            def _raw(self, name):
                """Attribute without unpacking the history of losses."""
                return self.__dict__[name] if name in self.__dict__ else getattr(self, name)

            def _make_result(self) -> dict:
                stateful = ("model", "optimizer", "scheduler", "scaler")
                return {
                    "stateful": {
                        k: getattr(self, k).state_dict() for k in stateful if getattr(self, k, None) is not None
                    },
                    "progress": self.progress_checker.state_dict(),
                    "addons": self.addon_state_dict(),
                    "rng": rng_state(self._first_device()),
                    "stop_reason": self._stop_reason,
                    "training": self.model.training,
                    "attributes": {name: self._raw(name) for name in self._copied},
                }

            def _take_result(self, result: dict) -> None:
                for name, value in result["stateful"].items():
                    getattr(self, name).load_state_dict(value)
                self.progress_checker.load_state_dict(result["progress"])
                self.load_addon_state_dict(result["addons"])
                self.__dict__.update(result["attributes"])
                self.model.train(result["training"])
                set_rng_state(result["rng"], self._first_device())

            # Processes started by torchrun

            def _join_processes(self) -> None:
                _at_exit(_wait_for_gloo)  # also for a group of the user
                if not dist.is_initialized():
                    # Kept until the process ends, because torchrun's store does not support a second start.
                    self._init_process_group()
                    _at_exit(_close_process_group)

            # Every process

            def _init_process_group(self, **options) -> None:
                backend = self.backend
                if backend is None:
                    cuda = torch.device(self.device[0]).type == "cuda"
                    backend = "nccl" if cuda and dist.is_nccl_available() else "gloo"
                dist.init_process_group(backend, timeout=timedelta(seconds=self.timeout), **options)

            def _train_together(self, n_epoch, loader, valid_loader, *, launch=None, **kwargs) -> None:
                rank, world_size = dist.get_rank(), dist.get_world_size()
                poll = {} if launch is None else {"poll": launch.poll}
                coordinator = distributed.Coordinator(rank, world_size, timedelta(seconds=self.timeout), **poll)
                self._check_agreement(coordinator, n_epoch)
                self._choose_rng(coordinator, spawned=launch is not None)
                loader = distributed.shard_loader(loader, rank, world_size, even=self.mode == "train")
                if valid_loader is not None:
                    valid_loader = distributed.shard_loader(valid_loader, rank, world_size, even=False)
                device = torch.device(self.device[0])
                module, silent = self.model, self._silent
                if launch is not None and rank == 0:
                    open(launch.path("started"), "w").close()
                try:
                    self._distributed, self._silent = coordinator, rank != 0
                    self.log_bar, log_bar = self.log_bar and rank == 0, self.log_bar
                    if self._divides_model:
                        self._shards = self._divide(coordinator, device, module, same_weights=launch is not None)
                        self.model = self._shards.model
                    elif self.mode == "train":
                        through_cpu = distributed.gloo_crashes(device, dist.get_backend())
                        if through_cpu:
                            distributed.check_reducible(module, self.ddp_options)
                        ids = [device] if device.type == "cuda" else None
                        self.model = DDP(module, device_ids=ids, **self.ddp_options)
                        if through_cpu:
                            self.model.register_comm_hook(world_size, distributed.reduce_on_cpu)
                    super().run(n_epoch, loader, valid_loader, **kwargs)
                    self._sync_buffers()
                    if self._shards is not None:
                        self._shards.finish()
                    # The next run or a checkpoint continues the random numbers of every rank.
                    rng = snapshot(rng_state([device]), "rng")
                    self._other_rng, self._other_rng_loaded = coordinator.all_gather(rng)[1:], False
                finally:
                    if self._shards is not None:
                        self._shards.discard()
                    self._shards = None
                    self.model, self._distributed, self._silent, self.log_bar = module, None, silent, log_bar

            def _divide(self, coordinator, device, module, same_weights: bool):
                from .. import _sharding as sharding  # slow to import

                sharding.check_device(device, dist.get_backend())
                if any(m._compiled_call_impl is not None or hasattr(m, "_orig_mod") for m in module.modules()):
                    warnings.warn('With strategy="fsdp", the model trains without compilation.')
                if not same_weights:
                    sharding.share_weights(module, coordinator.group)
                optimizer = self.optimizer if self.mode == "train" else None
                return sharding.ShardedModel(module, optimizer, device, self.fsdp_layers, self.fsdp_options)

            def _check_agreement(self, coordinator, n_epoch) -> None:
                """DDP copies only the model from rank 0. Everything else has to be the same already."""
                progress = self.progress_checker
                own = {
                    "epochs to run": n_epoch,
                    "mode": self.mode,
                    "completed epochs": progress.completed_epochs,
                    "optimizer updates": progress.optimizer_updates,
                    "best loss": float(self.loss_buffer),
                    "loaded checkpoint": self._other_rng_loaded,
                    "learning rates": [float(g["lr"]) for g in self.optimizer.param_groups] if self.optimizer else [],
                }
                ranks = coordinator.all_gather(own)
                different = [
                    f"{name}: {[r[name] for r in ranks]}" for name in own if len({str(r[name]) for r in ranks}) > 1
                ]
                if different:
                    raise ValueError(
                        "The processes start from different states. If they resume, every process has to load the same "
                        "checkpoint, which is written by rank 0 only.\n- " + "\n- ".join(different)
                    )

            def _choose_rng(self, coordinator, spawned: bool) -> None:
                """Give every rank its own random numbers, continuing those of an earlier run if there was one."""
                if not spawned and not self._other_rng_loaded:
                    return  # the script that torchrun started is in charge
                known = len(self._other_rng) == coordinator.world_size - 1
                seed = None if known else coordinator.broadcast(distributed.draw_seed())
                if coordinator.rank == 0:
                    return
                if known:
                    set_rng_state(self._other_rng[coordinator.rank - 1], [torch.device(self.device[0])])
                else:
                    distributed.seed_everything((seed + coordinator.rank) % 2**63)

            def _own_model(self):
                return self.model.module if self._distributed is not None and type(self.model) is DDP else self.model

            def _sync_buffers(self) -> None:
                """Use the buffers of rank 0, such as BatchNorm statistics, on every rank."""
                for buffer in self._own_model().buffers():
                    value = buffer.contiguous()  # required by NCCL
                    dist.broadcast(value, 0)
                    if value is not buffer:
                        buffer.copy_(value)

            def _execute_batch(self, batch, /, **kwargs):
                if self._distributed is None or self.mode == "train" or type(self.model) is not DDP:
                    return super()._execute_batch(batch, **kwargs)
                # Ranks may have different numbers of evaluation batches, so DDP must not wait for the others.
                wrapper, self.model = self.model, self.model.module
                try:
                    super()._execute_batch(batch, **kwargs)
                finally:
                    wrapper.training = self.model.training
                    self.model = wrapper

            def _step_scheduler(self, loss, /, **kwargs):
                plateau = isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau)
                if (
                    self._distributed is not None
                    and plateau
                    and self.scheduler_step_on_batch
                    and "metrics" not in kwargs
                ):
                    # Every rank has another loss, but all need the same learning rate.
                    loss = self._distributed.mean(float(loss.detach()))
                super()._step_scheduler(loss, **kwargs)

            def _batches(self, loader, state):
                coordinator = self._distributed
                if coordinator is None or state is None:
                    yield from super()._batches(loader, state)
                    return
                distributed.renew_order(loader, coordinator, self.progress_checker.completed_epochs)
                iterator, count, size = self._start_iterator(loader), 0, len(loader)
                # Every rank takes part in each forward pass of a divided model, also without a batch of its own.
                together = self._shards is not None and self.mode != "train"
                spare, provided = None, [False] * coordinator.world_size
                while True:
                    batch = None
                    if count >= size:
                        status = distributed.END
                    elif state.stop_reason is not None:
                        status = distributed.PENDING
                    else:
                        try:
                            batch = next(iterator)
                            status = distributed.EMPTY if self._empty_batch(batch) else distributed.BATCH
                            count += 1
                        except StopIteration:
                            status, count = distributed.END, size
                        except Exception as e:
                            if not self._workers_interrupted(e, loader, state):
                                raise
                            status = distributed.PENDING  # Ctrl+C ended the loader workers
                    # All ranks meet here before every batch, so that they stop or continue together.
                    statuses, stopped = coordinator.exchange(status, state)
                    if all(status == distributed.END for status in statuses):
                        return
                    if stopped:
                        state.interrupted = True
                        return
                    if self.mode == "train" and len(set(statuses)) > 1:
                        raise RuntimeError(
                            "Training batches differ between ranks: some are empty or missing. Every rank needs the "
                            "same number of nonempty batches."
                        )
                    if together and distributed.BATCH in statuses:
                        provided = [seen or s == distributed.BATCH for seen, s in zip(provided, statuses)]
                        if not all(provided):
                            source = statuses.index(distributed.BATCH)
                            shared = coordinator.all_gather(batch if coordinator.rank == source else None)[source]
                            spare = shared if spare is None else spare
                            provided = [True] * coordinator.world_size
                        if status == distributed.BATCH:
                            spare = batch
                        else:
                            self._join_forward(spare)
                    if status == distributed.BATCH:
                        yield count, batch

            def _join_forward(self, batch) -> None:
                """Load the parameters that other ranks need for their batch. The result does not count."""
                self.model.eval()
                with torch.no_grad():
                    self._forward_loss(self._transfer_batch(batch))

            def _stop_agreed(self, state) -> bool:
                if self._distributed is None:
                    return super()._stop_agreed(state)
                return self._distributed.exchange(distributed.PENDING, state)[1]

            def _epoch_metrics(self, state):
                coordinator = self._distributed
                if coordinator is None or state is None:
                    return super()._epoch_metrics(state)
                if self.mode == "train":
                    self._sync_buffers()
                log = self._current_log()
                shards = coordinator.gather(dict(log))
                result = None
                if coordinator.rank == 0:
                    # Batch k of every rank, then batch k + 1. This is the original order of evaluation batches.
                    for key in dict.fromkeys(key for shard in shards for key in shard):
                        columns = [shard.get(key, []) for shard in shards]
                        rows = range(max(map(len, columns)))
                        log[key] = [column[i] for i in rows for column in columns if i < len(column)]
                    result = super()._epoch_metrics(state), log.get("loss")
                metrics, losses = coordinator.broadcast(result)
                if losses is not None:
                    log["loss"] = losses
                return metrics

        return MultiGPUTrainer
