"""Single checks of zae doctor --distributed. Each runs in its own Python process, because PyTorch may crash."""

import os
import sys
import tempfile
from datetime import timedelta
from typing import Sequence

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, TensorDataset

from zae_engine.trainer import Trainer
from zae_engine.trainer.addons import MultiGPUAddon


def broadcast(device: torch.device) -> None:
    """Copy a tensor from the first process."""
    x = torch.full((4,), dist.get_rank() + 1.0, device=device)
    dist.broadcast(x, 0)
    assert x.tolist() == [1.0] * 4, f"Unexpected result {x.tolist()}"


def all_reduce(device: torch.device) -> None:
    """Sum a tensor over all processes."""
    x = torch.ones(4, device=device)
    dist.all_reduce(x)
    assert x.tolist() == [2.0] * 4, f"Unexpected result {x.tolist()}"


def ddp(device: torch.device) -> None:
    """Average gradients with DistributedDataParallel."""
    model = torch.nn.Linear(3, 1).to(device)
    model = DistributedDataParallel(model, device_ids=[device] if device.type == "cuda" else None)
    model(torch.full((2, 3), dist.get_rank() + 1.0, device=device)).sum().backward()
    gradient = model.module.weight.grad.tolist()
    assert gradient == [[3.0] * 3], f"Unexpected result {gradient}"


TORCH_CHECKS = {check.__name__: check for check in (broadcast, all_reduce, ddp)}


def _process(rank: int, name: str, backend: str, devices: Sequence[str], path: str) -> None:
    device = torch.device(devices[rank])
    if device.type == "cuda":
        torch.cuda.set_device(device)
    store = dist.FileStore(path, len(devices))
    dist.init_process_group(backend, store=store, rank=rank, world_size=len(devices), timeout=timedelta(seconds=30))
    TORCH_CHECKS[name](device)
    dist.destroy_process_group()
    # The check passed. A thread of Gloo may still release tensors, and would abort the end of the interpreter.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


class Task(Trainer):
    def train_step(self, batch):
        x, y = batch
        return {"loss": (self.model(x) - y).square().mean()}

    test_step = train_step


def training(backend: str, devices: Sequence[str]) -> None:
    """Train with MultiGPUAddon, and compare with one process that uses the doubled batch size."""
    torch.manual_seed(0)
    x = torch.randn(32, 3)
    data = TensorDataset(x, x.sum(1, keepdim=True))
    weights = []
    for count in (1, len(devices)):
        torch.manual_seed(1)
        model = torch.nn.Linear(3, 1)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        targets = [torch.device(device) for device in devices[:count]]
        trainer = Task.add_on(MultiGPUAddon)(
            model, targets, "train", optimizer, log_bar=False, backend=backend, timeout=30
        )
        loader = DataLoader(data, batch_size=8 // count)
        trainer.run(2, loader, loader)
        weights.append(model.weight.detach().cpu())
    assert torch.allclose(*weights, atol=1e-4), f"Weights differ: {weights[0].tolist()} and {weights[1].tolist()}"


def run(name: str, backend: str, *devices: str) -> None:
    """Run one check and raise if it fails."""
    if name == "training":
        return training(backend, devices)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
        mp.spawn(_process, (name, backend, devices, os.path.join(directory, "store")), nprocs=len(devices))


if __name__ == "__main__":
    from zae_cli.modules import distributed_checks  # new processes find the classes under this name

    distributed_checks.run(*sys.argv[1:])
