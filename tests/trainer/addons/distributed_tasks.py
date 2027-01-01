"""Importable classes for processes started by test_mpu.py, and a script for torchrun and signals."""

import json
import os
import signal
import sys
import time

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, TensorDataset

from zae_engine.trainer import Trainer
from zae_engine.trainer import _distributed as distributed
from zae_engine.trainer.addons import (
    AddOnSpec,
    HookResult,
    LifecycleAddon,
    MultiGPUAddon,
    PrecisionMixerAddon,
    SignalHandlerAddon,
    StateManagerAddon,
    WandBLoggerAddon,
)

CPU = torch.device("cpu")


def rank():
    return dist.get_rank() if dist.is_initialized() else 0


class WatchedTask(Trainer):
    """Ask for a stop like zae watch does, from the process that records."""

    request = False

    def train_step(self, batch):
        x, y = batch
        path = dict(self._lifecycle_addons)["zae.watch"].watch_path
        if self.request and rank() == 0 and self.progress_checker.consumed_batches % 4 == 2:
            (path / "stop").touch()
        time.sleep(0.02 if self.request else 0)  # the record looks for the request every 0.5 seconds
        return {"loss": (self.model(x) - y).square().mean()}

    test_step = train_step


class Task(Trainer):
    """fault is (kind, rank, number of consumed batches on that rank)."""

    fault = None

    def train_step(self, batch):
        if self.fault and self.fault[1:] == (rank(), self.progress_checker.consumed_batches):
            self.fail(self.fault[0])
        if self.fault and (self.fault[0], self.fault[2]) == ("stuck", self.progress_checker.consumed_batches):
            time.sleep(600)  # like a rank whose communication does not notice the failed one
        x, y = batch
        prediction = self.model(x)
        result = {"loss": (prediction - y).square().mean() * getattr(self, "weight", 1), "output": prediction}
        if getattr(self, "show_samples", False):
            result["first"] = x[:, 0]
        return result

    def test_step(self, batch):
        return self.train_step(batch)

    def fail(self, kind):
        if kind == "stop":
            self.request_stop(f"rank {rank()}")
        elif kind == "exit":
            os._exit(7)
        else:
            raise ArithmeticError(f"broken on rank {rank()}")

    def metric_on_epoch_end(self):
        output = torch.cat(self._current_log()["output"])
        # first and last depend on the order, mean on the outputs of every rank.
        return {
            "samples": float(len(output)),
            "first": float(output[0]),
            "last": float(output[-1]),
            "mean": float(output.mean()),
        }


class Events(LifecycleAddon):
    """Appends one line per event to a file of each rank."""

    addon_spec = AddOnSpec("test.events")

    def __init__(self, *, events):
        self.events = events

    def write(self, *values):
        with open(f"{self.events}{rank()}", "a") as stream:
            stream.write(json.dumps(values) + "\n")

    def on_epoch_commit(self, trainer, context):
        self.write("commit", dict(context.metrics))

    def on_stop(self, trainer, context):
        self.write("stop", context.stop_reason)

    def on_error(self, trainer, context, error):
        self.write("error", type(error).__name__)

    def cleanup(self, trainer, context):
        self.write("cleanup")


class Report(LifecycleAddon):
    """Shows what every rank trained on and with, and stops or signals at the end of the last epoch."""

    addon_spec = AddOnSpec("test.report")

    def __init__(self, *, report, late=None):
        self.report, self.late = report, late

    def on_epoch_commit(self, trainer, context):
        model = trainer._own_model()
        with open(f"{self.report}{context.rank}", "a") as stream:
            lr = trainer.optimizer.param_groups[0]["lr"]
            stream.write(json.dumps([lr, [p.sum().item() for p in model.parameters()]]) + "\n")
        if self.late == "signal" and context.rank == 0:
            os.kill(os.getppid(), signal.SIGTERM)
            time.sleep(0.5)
        elif self.late == "stop" and context.rank == 1:
            return HookResult(stop="late")

    def on_stop(self, trainer, context):
        with open(f"{self.report}{context.rank}", "a") as stream:
            stream.write(json.dumps(context.stop_reason) + "\n")


class Tracked(torch.optim.SGD):
    """Has an attribute and a hook, which torch does not pickle."""

    def __init__(self, parameters, lr):
        super().__init__(parameters, lr=lr)
        self.factor = 1.0
        self.register_step_post_hook(track)

    def step(self, closure=None):
        self.tracked = self.factor
        return super().step(closure)


def track(optimizer, args, kwargs):
    group = optimizer.param_groups[0]
    group["hooks"] = group.get("hooks", 0) + optimizer.tracked


class BrokenSave(LifecycleAddon):
    """Lets writing the best model fail on rank 0."""

    addon_spec = AddOnSpec("test.broken_save")

    def on_start(self, trainer, context):
        def save_state():
            raise OSError("disk full")

        trainer.save_state = save_state


def drop_second(samples):
    """Collate to an empty batch if it starts with the second sample, which belongs to rank 1."""
    x, y = map(torch.stack, zip(*samples))
    return None if x[0, 0] == 1 else (x, y)


class Slow(TensorDataset):
    def __getitem__(self, index):
        time.sleep(0.01)
        return super().__getitem__(index)


class Blocks(torch.nn.Module):
    """
    Layers of odd sizes, a shared and a frozen parameter, and buffers.

    Do not compare results of AdamW with BatchNorm. Some gradients before it are zero up to rounding, which AdamW
    turns into full updates. Rounding differs between processors, so results do as well.
    """

    def __init__(self, dropout=0.0, norm=False):
        super().__init__()
        self.first = torch.nn.Linear(3, 7)
        self.blocks = torch.nn.ModuleList(
            [
                torch.nn.Sequential(
                    torch.nn.Linear(7, 7), torch.nn.BatchNorm1d(7) if norm else torch.nn.Identity(), torch.nn.GELU()
                )
                for _ in range(3)
            ]
        )
        self.dropout = torch.nn.Dropout(dropout)
        self.last = torch.nn.Linear(7, 1)
        self.last.bias.requires_grad_(False)
        self.blocks[2][0].weight = self.blocks[0][0].weight

    def forward(self, x):
        x = self.first(x)
        for block in self.blocks:
            x = x + block(x)
        return self.last(self.dropout(x))


class Momentum(torch.optim.SGD):
    def __init__(self, parameters, lr):
        super().__init__(parameters, lr=lr, momentum=0.9)


class Uneven(torch.optim.Optimizer):
    """One state in the shape of the parameter, one value per parameter, a plain number and an empty entry."""

    def __init__(self, parameters, lr):
        super().__init__(parameters, dict(lr=lr))

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if not state:
                    state.update(mean=torch.zeros_like(p), scale=torch.ones(3), count=0, empty=None)
                state["count"] += 1
                state["mean"].mul_(0.5).add_(p.grad)
                p.sub_(state["mean"], alpha=group["lr"] / state["count"])


def make(*addons, devices=(CPU, CPU), dropout=0.0, norm=False, seed=0, blocks=False, optimizer=None, **options):
    torch.manual_seed(seed)
    layers = [
        torch.nn.Linear(3, 8),
        torch.nn.BatchNorm1d(8) if norm else torch.nn.Identity(),
        torch.nn.Dropout(dropout),
    ]
    model = Blocks(dropout, norm) if blocks else torch.nn.Sequential(*layers, torch.nn.Linear(8, 1))
    optimizer = (optimizer or torch.optim.AdamW)(model.parameters(), lr=0.02)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 2, 0.5)
    addons = addons if len(devices) == 1 else (MultiGPUAddon, *addons)
    device = devices[0] if len(devices) == 1 else list(devices)
    trainer = Task.add_on(*addons)(
        model, device, "train", optimizer, scheduler, log_bar=False, gradient_clip=0.5, **options
    )
    torch.manual_seed(1)
    return trainer


def data(size=24, kind=TensorDataset):
    x = torch.arange(size * 3, dtype=torch.float32).reshape(size, 3) / 10
    x[:, 0] = torch.arange(size)
    return kind(x, x.sum(1, keepdim=True) / 100)


def loader(size=24, batch_size=4, shuffle=False, **options):
    return DataLoader(data(size), batch_size=batch_size, shuffle=shuffle, **options)


def outcome(trainer):
    p = trainer.progress_checker
    return {
        "weights": torch.cat([v.flatten().float().cpu() for v in trainer.model.state_dict().values()]).tolist(),
        "lr": trainer.optimizer.param_groups[0]["lr"],
        "best": float(trainer.loss_buffer),
        "progress": (p.completed_epochs, p.optimizer_updates),
        "metrics": (trainer.train_metrics, trainer.test_metrics),
    }


class Parts(LifecycleAddon):
    """Reports what each process holds, and saves a file by hand."""

    addon_spec = AddOnSpec("test.parts")

    def __init__(self, *, parts):
        self.parts = parts

    def on_epoch_commit(self, trainer, context):
        held = sum(p.to_local().numel() if hasattr(p, "to_local") else p.numel() for p in trainer.model.parameters())
        states = trainer.optimizer.state.values()
        moments = sum(v.to_local().numel() for s in states for v in s.values() if hasattr(v, "to_local"))
        with open(f"{self.parts}{context.rank}", "w") as stream:
            json.dump([held, moments, [type(b).__name__.startswith("FSDP") for b in trainer.model.modules()]], stream)
        trainer.save_model(f"{self.parts}.ckpt")


def launched(path, strategy="ddp"):
    """Run by torchrun. The local class shows that nothing is sent between processes."""

    class Local(Task):
        pass

    def build(name, seed):
        torch.manual_seed(seed + int(os.environ["RANK"]))
        model = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.Dropout(0.3), torch.nn.Linear(4, 1))
        # DDP starts from the weights of rank 0.
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.02)
        options = {"save_path": os.path.join(path, name), "checkpoint_every": 1, "strategy": strategy}
        cls = Local.add_on(MultiGPUAddon, StateManagerAddon)
        return cls(model, CPU, "train", optimizer, log_bar=False, **options)

    full = build("full", 3)
    full.run(4, loader(shuffle=True), loader(18, 5))
    half = build("half", 3)
    half.run(2, loader(shuffle=True), loader(18, 5))
    half.save_checkpoint(os.path.join(path, "half", "epoch2.ckpt"))
    resumed = build("half", 50)
    resumed.load_checkpoint()
    resumed.run(2, loader(shuffle=True), loader(18, 5))
    resumed.save_model(os.path.join(path, f"manual{os.environ['RANK']}"))
    # Only rank 0 loads, as with separate disks.
    alone = build("half", 3)
    alone.save_path = os.path.join(path, "alone")
    if os.environ["RANK"] == "0":
        alone.load_checkpoint(os.path.join(path, "half", "epoch2.ckpt"))
    try:
        alone.run(1, loader())
    except ValueError as e:
        with open(os.path.join(path, f"disagree{os.environ['RANK']}"), "w") as stream:
            stream.write(str(e))
    with open(os.path.join(path, f"launched{os.environ['RANK']}"), "w") as stream:
        json.dump([outcome(full), outcome(resumed)], stream)


def reduced(rank, path):
    """Compare gradients averaged by DDP and in CPU memory."""
    store = dist.FileStore(os.path.join(path, "store"), 2)
    dist.init_process_group("gloo", store=store, rank=rank, world_size=2)
    gradients = []
    for hook in (False, True):
        model = torch.nn.Linear(3, 1)
        torch.nn.init.ones_(model.weight)
        model = torch.nn.parallel.DistributedDataParallel(model)
        if hook:
            model.register_comm_hook(2, distributed.reduce_on_cpu)
        model(torch.full((2, 3), rank + 1.0)).sum().backward()
        gradients.append(model.module.weight.grad)
    assert torch.equal(*gradients) and gradients[0].tolist() == [[3.0] * 3]
    dist.destroy_process_group()
    os._exit(0)  # without the end of the interpreter, which a thread of Gloo can abort


class Announce(LifecycleAddon):
    addon_spec = AddOnSpec("test.announce")

    def on_batch_end(self, trainer, context):
        if context.rank == 0 and context.consumed_batches == 10:
            print("READY", os.getpid(), flush=True)
            if os.name == "nt":
                os.kill(0, signal.CTRL_C_EVENT)  # reaches every process of this console


def interrupted(path):
    """Started by a test that sends signals."""
    if os.name == "nt":
        import ctypes

        assert ctypes.windll.kernel32.SetConsoleCtrlHandler(None, False)
    trainer = make(SignalHandlerAddon, StateManagerAddon, Announce, save_path=path, checkpoint_every=1)
    slow = DataLoader(data(64, Slow), batch_size=4, num_workers=1)
    trainer.run(1000, slow)
    print("STOPPED", trainer.stop_reason, trainer.progress_checker.completed_epochs, flush=True)
    trainer.load_checkpoint()
    print("RESUMABLE", trainer.progress_checker.completed_epochs, flush=True)


if __name__ == "__main__":
    {"launched": launched, "interrupted": interrupted}[sys.argv[1]](*sys.argv[2:])
