"""Training of a model whose parameters are divided between processes, with FSDP2 of PyTorch."""

import copy
from collections import Counter, defaultdict
from contextlib import contextmanager
from typing import Iterable, List, Optional, Sequence, Type

import torch
import torch.distributed as dist
import torch.nn as nn
from torch._dynamo import OptimizedModule
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import DTensor, Replicate, distribute_tensor


def check_device(device: torch.device, backend: str) -> None:
    if device.type == "cuda" and "nccl" not in backend:
        raise ValueError(
            'strategy="fsdp" needs the backend NCCL for CUDA. It does not exist on Windows, and needs one GPU per process.'
        )


def _uses(model: nn.Module) -> Counter:
    """How often each parameter occurs. Parameters of shared layers occur several times."""
    return Counter(id(p) for _, p in model.named_parameters(remove_duplicate=False))


def layers_to_shard(model: nn.Module, types: Optional[Sequence[Type[nn.Module]]] = None) -> List[nn.Module]:
    """
    Layers that are loaded onto the device one after another, inner ones first.

    By default these are the elements of ModuleList and Sequential that contain further modules. A layer that shares
    parameters with the rest of the model is left out, because both have to be loaded together.
    """

    def blocks(module: nn.Module) -> Iterable[nn.Module]:
        for child in module.children():
            yield from blocks(child)
            listed = isinstance(module, (nn.ModuleList, nn.Sequential))
            if listed and any(True for _ in child.children()) and type(child).forward is not nn.Module.forward:
                yield child

    if types is None:
        found = list(blocks(model))
    else:
        found = [m for m in reversed(list(model.modules())) if isinstance(m, tuple(types)) and m is not model]
        if not found:
            raise ValueError(f"The model has no layers of {[t.__name__ for t in types]}.")
    total, chosen = _uses(model), []
    for module in dict.fromkeys(found):
        own = _uses(module)
        if own and all(total[key] == count for key, count in own.items()):
            chosen.append(module)
    return chosen


def _without_compilation(model: nn.Module) -> nn.Module:
    """Replace what torch.compile wrapped by the original modules."""
    while isinstance(model, OptimizedModule):
        model = model._orig_mod
    for module in list(model.modules()):
        for name, child in module._modules.items():
            while isinstance(child, OptimizedModule):
                module._modules[name] = child = child._orig_mod
    return model


class ShardedModel:
    """
    A working copy of a model, of which every process holds one part.

    The original stays complete in CPU memory. ``whole`` updates it, together with the optimizer, which works on the
    parts otherwise. All methods but ``discard`` are collective.
    """

    def __init__(self, model, optimizer, device: torch.device, layers=None, options: Optional[dict] = None):
        self.original, self.optimizer = model, optimizer
        self.mesh = init_device_mesh(device.type, (dist.get_world_size(),))
        self.device = device
        source = list(model.parameters())
        # The copy shares the memory of the original. Dividing a parameter gives it memory of its own.
        memo = {id(p): nn.Parameter(p.detach(), requires_grad=p.requires_grad) for p in source}
        self.model = _without_compilation(copy.deepcopy(model, memo))
        copies = {id(memo[id(p)]): p for p in source}
        names = [(name, copies[id(p)]) for name, p in self.model.named_parameters()]
        for module in (*layers_to_shard(self.model, layers), self.model):
            fully_shard(module, mesh=self.mesh, **(options or {}))
        parts = dict(self.model.named_parameters())
        self.pairs = [(p, parts[name]) for name, p in names]
        self._inside = False
        self._whole_optimizer = self._optimizer_contents()
        if optimizer is not None:
            part_of = {id(p): part for p, part in self.pairs}
            groups, state = self._whole_optimizer
            divided = defaultdict(dict)
            for p, values in state.items():
                part = part_of[id(p)]
                divided[part] = {key: self._divide(value, p, part) for key, value in values.items()}
            self._use([[part_of[id(p)] for p in group] for group in groups], divided)

    def _divide(self, value, whole, part):
        if not isinstance(value, torch.Tensor) or value.ndim == 0:
            return value
        # States of another shape, such as one value per row, are the same everywhere.
        placements = part.placements if value.shape == whole.shape else [Replicate()]
        return distribute_tensor(value.to(self.device), self.mesh, placements, src_data_rank=None)

    def _optimizer_contents(self):
        if self.optimizer is None:
            return None
        return [list(group["params"]) for group in self.optimizer.param_groups], self.optimizer.state

    def _use(self, groups, state) -> None:
        # Schedulers refer to the optimizer and its groups, so both stay the same objects.
        for group, params in zip(self.optimizer.param_groups, groups):
            group["params"] = params
        self.optimizer.state = state

    @torch.no_grad()
    def _collect(self, optimizer: bool) -> None:
        """Update the original, and the optimizer if requested."""
        for whole, part in self.pairs:
            whole.copy_(part.full_tensor())
        for whole, own in zip(self.original.buffers(), self.model.buffers()):
            whole.copy_(own)
        if optimizer and self.optimizer is not None:
            whole_of = {id(part): p for p, part in self.pairs}
            groups, state = self._optimizer_contents()
            collected = defaultdict(dict)
            for part, values in state.items():
                collected[whole_of[id(part)]] = {
                    k: v.full_tensor().cpu() if isinstance(v, DTensor) else v for k, v in values.items()
                }
            self._use([[whole_of[id(p)] for p in group] for group in groups], collected)

    @contextmanager
    def whole(self, optimizer: bool = True):
        """Make the original model and optimizer complete. Within, nothing more is exchanged between processes."""
        if self._inside:
            yield
            return
        parts = self._optimizer_contents()
        self._collect(optimizer)
        self._inside = True
        try:
            yield
        finally:
            self._inside = False
            if parts is not None:
                self._use(*parts)

    def finish(self) -> None:
        """Leave the complete state in the original model and optimizer."""
        self._collect(optimizer=True)
        self.original.train(self.model.training)
        self._whole_optimizer = None

    def discard(self) -> None:
        """Give the optimizer back as it was before training, unless finish did. Other processes may have failed."""
        if self._whole_optimizer is not None:
            self._use(*self._whole_optimizer)


def share_weights(model: nn.Module, group) -> None:
    """Copy parameters and buffers from rank 0 to all processes, in CPU memory."""
    for tensor in (*model.parameters(), *model.buffers()):
        if not tensor.numel():
            continue
        data = tensor.detach().cpu().contiguous().reshape(-1)
        dist.broadcast(data.view(torch.uint8), 0, group=group)  # Gloo does not know every type
        tensor.detach().copy_(data.view(tensor.shape))
