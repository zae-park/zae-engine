"""Trainer.smoke reports what a training needs, and leaves no trace."""

import random
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from zae_engine.trainer import SmokeReport, Trainer, _smoke
from zae_engine.trainer.addons import LifecycleAddon, PrecisionMixerAddon, StateManagerAddon


@pytest.fixture(autouse=True)
def noise(monkeypatch):
    global Noise
    monkeypatch.syspath_prepend(str(Path(__file__).parent))  # new processes copy it
    from noisy_data import Noise


class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = torch.nn.Sequential(
            torch.nn.Linear(3, 4), torch.nn.BatchNorm1d(4), torch.nn.Dropout(0.5), torch.nn.Linear(4, 1)
        )
        self.register_buffer("calls", torch.zeros(()), persistent=False)

    def forward(self, x):
        self.calls += 1
        return self.layers(x)


class Task(Trainer):
    count = 0

    def train_step(self, batch):
        self.count += 1
        return {"loss": self.model(batch).square().mean(), "output": torch.rand(4, 5)}

    test_step = train_step


class Metric(Task):
    def metric_on_epoch_end(self):
        return {"total": float(torch.cat(self._current_log()["output"]).sum())}


def build(cls=Task, optimizer=torch.optim.Adam, schedule=False, **options):
    torch.manual_seed(0)
    random.seed(0)
    np.random.seed(0)
    model = Net()
    options.setdefault("gradient_clip", 1.0)
    optimizer = optimizer(model.parameters(), lr=0.01)
    if schedule:
        options.update(
            scheduler=torch.optim.lr_scheduler.OneCycleLR(optimizer, 0.1, total_steps=100),
            scheduler_step_on_batch=True,
        )
    return cls(model, "cpu", "train", optimizer, **options)


def state(trainer):
    model = {k: v.clone() for k, v in trainer.model.state_dict().items()}
    return {
        "model": [*model.values(), trainer.model.calls.clone()],
        "optimizer": [v for s in trainer.optimizer.state.values() for v in s.values()],
        "rate": trainer.optimizer.param_groups[0]["lr"],
        "momentum": trainer.optimizer.param_groups[0].get("betas"),
        "progress": trainer.progress_checker.state_dict(),
        "losses": [float(x) for x in trainer.loss_history_train],
        "metrics": (dict(trainer.train_metrics), dict(trainer.test_metrics)),
        "best": float(trainer.loss_buffer),
        "random": (random.random(), float(np.random.rand()), float(torch.rand(()))),
        "count": trainer.count,
    }


def same(a, b):
    for key in a:
        if key in ("model", "optimizer"):
            assert len(a[key]) == len(b[key]) and all(map(torch.equal, a[key], b[key])), key
        else:
            assert a[key] == b[key], key


def loaders(workers=0):
    options = {"num_workers": workers, "persistent_workers": bool(workers)}
    if workers:
        options["multiprocessing_context"] = "spawn"  # as on Windows
    return (
        DataLoader(Noise(), 4, shuffle=True, generator=torch.Generator().manual_seed(3), **options),
        DataLoader(Noise(), 4, **options),
    )


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"schedule": True},
        {"cls": Metric, "optimizer": torch.optim.SGD},
        {"cls": Task.add_on(PrecisionMixerAddon), "precision": "bf16"},
        {"optimizer": torch.optim.AdamW, "workers": 1},
    ],
    ids=["plain", "scheduler", "metric", "precision", "workers"],
)
def test_training_is_the_same_as_without_smoke(options):
    workers = options.pop("workers", 0)
    results = []
    for smoke in (False, True):
        trainer = build(**options)
        loader, valid = loaders(workers)
        for _ in range(2):  # also with a trainer that has trained before
            if smoke:
                trainer.smoke(loader, valid)
            trainer.run(1, loader, valid)
        results.append(state(trainer))
    same(*results)


def test_objects_stay_the_same():
    trainer = build()
    trainer.run(1, *loaders())
    frozen = trainer.model.layers[1].eval()
    parameters, groups = list(trainer.model.parameters()), trainer.optimizer.param_groups[0]
    gradients = [p.grad for p in parameters]
    values = [g.clone() for g in gradients]
    momentum = trainer.optimizer.state[parameters[0]]["exp_avg"]
    kept = {k: v for k, v in trainer.__dict__.items()}
    trainer.smoke(*loaders())
    assert trainer.__dict__.keys() == kept.keys() and all(trainer.__dict__[k] is kept[k] for k in kept)
    assert all(a is b for a, b in zip(parameters, trainer.model.parameters()))
    assert all(p.grad is g and torch.equal(g, v) for p, g, v in zip(parameters, gradients, values))
    assert trainer.optimizer.param_groups[0] is groups
    assert trainer.optimizer.state[parameters[0]]["exp_avg"] is momentum
    assert not frozen.training and trainer.model.training


@pytest.mark.parametrize("place", ["train_step", "test_step", "metric_on_epoch_end"])
def test_errors_are_raised_and_the_state_is_restored(place):
    def fail(self, *_):
        if place != "train_step" or self.progress_checker.consumed_batches == 2:
            raise KeyError("mine")
        return Task.train_step(self, *_)

    trainer = build(type("Failing", (Task,), {place: fail}))
    before = state(trainer)
    random_state = torch.get_rng_state()
    with pytest.raises(KeyError, match="mine") as error:
        trainer.smoke(*loaders())
    assert "Trainer.smoke" in error.value.__notes__[0]
    assert torch.equal(torch.get_rng_state(), random_state)
    after = state(trainer)
    before.pop("random"), after.pop("random")
    same(before, after)
    assert trainer._run_state is None and trainer.mode == "train" and not trainer._validating


def test_report(capsys):
    trainer = build(Metric)
    batches = [torch.rand(4, 3) for _ in range(100)]
    report = trainer.smoke(batches, batches[:30])
    assert isinstance(report, SmokeReport) and report.problems == ()
    assert (report.steps, report.valid_steps) == (100, 30)
    assert report.epoch_seconds == 100 * report.step_seconds + 30 * report.valid_step_seconds > 0
    assert report.kept == {"output": 100 * 4 * 5 * 4} and report.disk == report.gpu_limit == 0
    assert 0 < report.memory < 10**6 < report.memory_free
    output = capsys.readouterr()
    assert output.err == "" and output.out == f"{report}\n"
    lines = output.out.splitlines()
    assert lines[0] == "Smoke test" and lines[-1].split() == ["Result", "ready", "to", "train"]
    assert lines[1].split()[:3] == ["Training", "100", "steps"] and lines[2].split()[:3] == [
        "Validation",
        "30",
        "steps",
    ]


def test_steps_and_modes():
    class Counting(Task):
        seen = []

        def train_step(self, batch):
            self.seen.append(self._pass_name())
            return super().train_step(batch)

        test_step = train_step

    trainer = build(Counting)
    batches = [torch.rand(4, 3)] * 9
    trainer.smoke(batches, batches)
    assert Counting.seen == ["train"] * 5 + ["valid"] * 2
    Counting.seen.clear()
    trainer.smoke(batches, batches[:1], steps=20, valid_steps=3)
    assert Counting.seen == ["train"] * 9 + ["valid"]
    Counting.seen.clear()
    trainer.toggle("test")
    assert "Test " in str(trainer.smoke(batches, steps=1))
    assert Counting.seen == ["test"]


def test_time_leaves_out_the_first_step(monkeypatch):
    clock = iter([0.0, 10.0, 11.0, 12.5, 14.0])
    monkeypatch.setattr(_smoke.time, "perf_counter", lambda: next(clock))
    part = _smoke._FirstSteps([1] * 50, 4, None)
    assert list(part) == [1] * 4 and part.seconds() == pytest.approx(4 / 3)


def test_add_ons_and_files_are_left_alone(tmp_path):
    calls = []

    class Watching(LifecycleAddon):
        def on_start(self, trainer, context):
            calls.append("start")

    cls = Task.add_on(Watching, StateManagerAddon)
    trainer = build(cls, save_path=str(tmp_path), checkpoint_every=1)
    plain = build()
    batches = [torch.rand(4, 3)] * 3
    report = trainer.smoke(batches)
    assert not calls and not list(tmp_path.iterdir())
    assert report.memory > plain.smoke(batches).memory  # for the checkpoint
    trainer.run(1, batches)
    assert calls == ["start"] and list(tmp_path.iterdir())


def test_problems_stop_the_training(monkeypatch, capsys):
    trainer = build(Metric)
    batches = [torch.rand(4, 3)] * 100
    monkeypatch.setattr(_smoke, "available_memory", lambda: 1000)
    with pytest.raises(RuntimeError, match="would fail. An epoch needs .* but only 1.0 KB"):
        trainer.smoke(batches)
    assert "not ready" in capsys.readouterr().out
    monkeypatch.undo()

    class Broken(Task):
        def train_step(self, batch):
            return {"loss": self.model(batch).mean() * float("nan")}

        test_step = Task.train_step

    with pytest.raises(RuntimeError, match="loss of the train pass is not a finite"):
        build(Broken).smoke(batches)


def test_many_outputs_need_a_disk(monkeypatch):
    monkeypatch.setattr(_smoke.OutputStore, "limit", 1000)
    monkeypatch.setattr(_smoke, "temporary_directory", lambda: ".")
    usage = type("Usage", (), {"free": 2**50})
    monkeypatch.setattr(_smoke.shutil, "disk_usage", lambda path: usage)
    trainer, batches = build(Metric), [torch.rand(4, 3)] * 1000
    on_disk = trainer.smoke(batches)
    assert on_disk.disk == 80_000 and "for outputs" in str(on_disk)
    usage.free = 0
    in_memory = trainer.smoke(batches)
    assert in_memory.disk == 0 and in_memory.memory == on_disk.memory + 79_000


def test_growing_gpu_memory_is_found():
    part = _smoke._FirstSteps([1] * 9, 5, None)
    for values, expected in (
        ([50, 10, 20, 30, 40], 10),
        ([50, 10, 10, 10, 10], 0),
        ([9, 10, 20, 5, 9], 0),
        ([1, 2], 0),
    ):
        part._allocated = values
        assert part.growth() == expected


@pytest.mark.parametrize(
    "arguments, error, match",
    [
        ({"steps": 0}, ValueError, "steps"),
        ({"valid_steps": 1.5}, ValueError, "valid_steps"),
        ({"loader": []}, ValueError, "at least one batch"),
        ({"loader": iter([1])}, ValueError, "iterator"),
    ],
)
def test_wrong_arguments(arguments, error, match):
    with pytest.raises(error, match=match):
        build().smoke(**{"loader": [torch.rand(4, 3)], **arguments})


def test_several_devices_are_refused():
    trainer = build()
    trainer.device = [torch.device("cpu"), torch.device("cpu")]
    with pytest.raises(NotImplementedError, match="several devices"):
        trainer.smoke([torch.rand(4, 3)])


def test_no_call_during_a_run():
    def step(self, batch):
        self.smoke([batch])

    trainer = build(type("Nested", (Task,), {"train_step": step}))
    with pytest.raises(RuntimeError, match="during a run"):
        trainer.run(1, [torch.rand(4, 3)])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA.")
def test_cuda_memory_and_state():
    def make(cls=Task, **options):
        torch.manual_seed(0)
        model = torch.nn.Sequential(torch.nn.Linear(3, 1000), torch.nn.Dropout(), torch.nn.Linear(1000, 1))
        return cls(model, "cuda", "train", torch.optim.Adam(model.parameters()), **options)

    class Leaking(Task):
        def train_step(self, batch):
            self.total = getattr(self, "total", 0) + self.model(batch.repeat(1000, 1)).mean()
            return {"loss": self.total}

        test_step = Task.train_step

    batches = [torch.rand(8, 3) for _ in range(20)]
    for options in ({}, {"cls": Task.add_on(PrecisionMixerAddon), "precision": "fp16"}):
        results = []
        for smoke in (False, True):
            trainer = make(**options)
            if smoke:
                report = trainer.smoke(batches, batches)
                assert 0 < report.gpu_peak < report.gpu_limit and "GPU memory" in str(report)
            trainer.run(1, batches, batches)
            results.append([p.detach().cpu() for p in trainer.model.parameters()])
        assert all(map(torch.equal, *results))

    class Holding(Task):
        held = []

        def train_step(self, batch):
            self.held.append(torch.ones(2**20, device="cuda"))
            return super().train_step(batch)

    with pytest.raises(RuntimeError, match="Every step keeps 4.0 MB more GPU memory"):
        make(Holding).smoke(type("Long", (list,), {"__len__": lambda self: 10**7})(batches))
