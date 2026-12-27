"""Resumable checkpoints in a single process."""

import random
from collections import OrderedDict
from unittest.mock import patch

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from zae_engine.schedulers import CosineAnnealingScheduler, SchedulerChain, WarmUpScheduler
from zae_engine.trainer import Trainer
from zae_engine.trainer import _checkpoint
from zae_engine.trainer.addons import (
    AddOnSpec,
    CheckpointError,
    HookResult,
    LifecycleAddon,
    PrecisionMixerAddon,
    StateManagerAddon,
    mix_precision,
)

EPOCHS = 4


class Task(Trainer):
    def train_step(self, batch):
        x, y = batch
        noise = random.random() + np.random.rand()
        return {"loss": torch.nn.functional.mse_loss(self.model(x), y) * (1 + 0.1 * noise)}

    def test_step(self, batch):
        x, y = batch
        return {"loss": torch.nn.functional.mse_loss(self.model(x), y)}


class Counter(LifecycleAddon):
    addon_spec = AddOnSpec("counter")

    def __init__(self, *, stop_after_batches=None):
        self.epochs, self.stop_after = 0, stop_after_batches

    def on_batch_end(self, trainer, context):
        if self.stop_after and context.optimizer_updates >= self.stop_after:
            return HookResult(stop="test")

    def on_epoch_commit(self, trainer, context):
        self.epochs += 1

    def state_dict(self):
        return {"epochs": self.epochs}

    def load_state_dict(self, state, version):
        self.epochs = state["epochs"]


def seed(value):
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)


def loaders():
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(24, 3, generator=generator)
    data = TensorDataset(x, x.sum(1, keepdim=True))
    return DataLoader(data, batch_size=4, shuffle=True), DataLoader(data, batch_size=8)


def build(path, *, scheduler="chain", addons=(Counter,), width=8, seed_value=0, **kwargs):
    seed(seed_value)
    model = torch.nn.Sequential(
        torch.nn.Linear(3, width), torch.nn.BatchNorm1d(width), torch.nn.Dropout(0.3), torch.nn.Linear(width, 1)
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    lr = torch.optim.lr_scheduler
    options = {
        None: lambda: (None, False),
        "chain": lambda: (
            SchedulerChain(WarmUpScheduler(optimizer, 6), CosineAnnealingScheduler(optimizer, 6 * EPOCHS)),
            True,
        ),
        "step": lambda: (lr.StepLR(optimizer, 1, gamma=0.5), False),
        "multistep": lambda: (lr.MultiStepLR(optimizer, [1, 3]), False),
        "plateau": lambda: (lr.ReduceLROnPlateau(optimizer, patience=0), False),
        "onecycle": lambda: (lr.OneCycleLR(optimizer, 0.1, total_steps=6 * EPOCHS), True),
    }
    sched, on_batch = options[scheduler]()
    cls = Task.add_on(StateManagerAddon, *addons)
    return cls(
        model,
        torch.device("cpu"),
        "train",
        optimizer,
        sched,
        log_bar=False,
        scheduler_step_on_batch=on_batch,
        save_path=str(path),
        **kwargs,
    )


def equal(a, b):
    if isinstance(a, torch.Tensor):
        return torch.equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(map(equal, a, b))
    return a == b


# Resuming


@pytest.mark.parametrize("scheduler", [None, "chain", "step", "multistep", "plateau", "onecycle"])
def test_resumed_training_equals_uninterrupted_training(tmp_path, scheduler):
    train, valid = loaders()
    full = build(tmp_path / "full", scheduler=scheduler)
    full.run(EPOCHS, train, valid)

    first = build(tmp_path / "part", scheduler=scheduler, checkpoint_every=1)
    first.run(2, train, valid)

    # Another seed, so that anything not restored shows up as a difference.
    resumed = build(tmp_path / "part", scheduler=scheduler, checkpoint_every=1, seed_value=99)
    resumed.load_checkpoint()
    assert resumed.progress_checker.completed_epochs == 2
    resumed.run(EPOCHS - 2, train, valid)
    expected, actual = full._checkpoint_state(), resumed._checkpoint_state()
    for name in expected:
        assert equal(expected[name], actual[name]), name


def test_stop_mid_epoch_resumes_from_the_last_committed_epoch(tmp_path):
    train, valid = loaders()
    full = build(tmp_path / "full")
    full.run(EPOCHS, train, valid)

    # Six updates per epoch. This stops within the third epoch.
    stopped = build(tmp_path / "part", checkpoint_every=1, stop_after_batches=14)
    stopped.run(EPOCHS, train, valid)
    assert stopped.progress_checker.optimizer_updates == 14
    resumed = build(tmp_path / "part", seed_value=99)
    resumed.load_checkpoint()
    assert resumed.progress_checker.state_dict() == {
        "completed_epochs": 2,
        "consumed_batches": 18,
        "optimizer_updates": 12,
    }
    resumed.run(EPOCHS - resumed.progress_checker.completed_epochs, train, valid)
    assert equal(full._checkpoint_state(), resumed._checkpoint_state())


@pytest.mark.parametrize("precision", ["bf16", "fp16"])
def test_precision_and_scaler_resume(tmp_path, monkeypatch, precision):
    monkeypatch.setattr(mix_precision, "_supported", lambda mode, devices: True)
    train, valid = loaders()

    def create(path, **kwargs):
        return build(path, addons=(PrecisionMixerAddon, Counter), precision=precision, **kwargs)

    full = create(tmp_path / "full")
    full.run(EPOCHS, train, valid)
    first = create(tmp_path / "part", checkpoint_every=2)
    first.run(2, train, valid)
    resumed = create(tmp_path / "part", seed_value=99)
    resumed.load_checkpoint()
    resumed.run(2, train, valid)
    assert equal(full._checkpoint_state(), resumed._checkpoint_state())
    assert (full._checkpoint_state()["scaler"] is not None) == (precision == "fp16")


def test_checkpoint_every_and_separate_best_model(tmp_path):
    train, _ = loaders()
    trainer = build(tmp_path, checkpoint_every=2)
    trainer.run(1, train)
    assert not (tmp_path / "resume.ckpt").exists() and (tmp_path / "model.ckpt").exists()
    trainer.run(2, train)
    state = _checkpoint.read_checkpoint(tmp_path / "resume.ckpt")
    assert state["progress"]["completed_epochs"] == 2
    # Saved after the hooks of other add-ons, so their state includes the epoch.
    assert state["addons"]["counter"]["state"] == {"epochs": 2}
    default = build(tmp_path / "default")
    default.run(1, train)
    assert not (tmp_path / "default" / "resume.ckpt").exists()


def test_worse_epoch_after_resume_does_not_replace_the_best_model(tmp_path):
    train, _ = loaders()
    first = build(tmp_path)
    first.loss_buffer = 0.0
    first.save_state()
    first.save_checkpoint()
    best = (tmp_path / "model.ckpt").read_bytes()
    resumed = build(tmp_path, seed_value=1)
    resumed.weight_buffer["weight"] = [{}]
    resumed.load_checkpoint()
    assert not resumed.weight_buffer
    resumed.run(1, train)
    assert resumed.loss_buffer == 0.0
    assert (tmp_path / "model.ckpt").read_bytes() == best


def test_manual_checkpoint_and_wrapped_model(tmp_path):
    trainer = build(tmp_path)
    target = tmp_path / "manual.ckpt"
    assert trainer.save_checkpoint(target) == str(target)
    trainer.model = torch.nn.DataParallel(trainer.model)
    assert not any(k.startswith("module.") for k in trainer._checkpoint_state()["model"])
    trainer.load_checkpoint(target)
    assert torch.load(target, weights_only=True)["meta"]["versions"]["torch"]


# Rejected files


def test_missing_and_damaged_files(tmp_path):
    trainer = build(tmp_path)
    with pytest.raises(FileNotFoundError):
        trainer.load_checkpoint()
    path = tmp_path / "resume.ckpt"
    trainer.save_checkpoint()
    data = path.read_bytes()
    for content in (b"", b"text", data[: len(data) // 2]):
        path.write_bytes(content)
        with pytest.raises(CheckpointError, match="damaged"):
            trainer.load_checkpoint()


def test_unsafe_pickle_is_never_executed(tmp_path):
    executed = tmp_path / "executed"

    class Payload:
        def __reduce__(self):
            return (open, (str(executed), "w"))

    trainer = build(tmp_path)
    torch.save({"format": _checkpoint.FORMAT, "payload": Payload()}, tmp_path / "resume.ckpt")
    with pytest.raises(CheckpointError):
        trainer.load_checkpoint()
    assert not executed.exists()


@pytest.mark.parametrize(
    "change, message",
    [
        ({"format": "other"}, "not a checkpoint"),
        ({"version": 3}, "version 3"),
        ({"rng": None}, "lacks"),
        ({"model": [1]}, "invalid contents in .*model"),
        ({"rank_rng": 5}, "invalid contents in .*rank_rng"),
        ({"rank_rng": [5]}, "invalid contents in .*rank_rng"),
    ],
)
def test_schema_is_checked(tmp_path, change, message):
    trainer = build(tmp_path)
    path = trainer.save_checkpoint()
    state = {**torch.load(path, weights_only=True), **change}
    if "rng" in change:
        del state["rng"]
    torch.save(state, path)
    with pytest.raises(CheckpointError, match=message):
        trainer.load_checkpoint()


@pytest.mark.parametrize(
    "options, message",
    [
        ({"width": 4}, "another shape"),
        ({"scheduler": "step"}, "scheduler is"),
        ({"scheduler": None}, "scheduler is"),
        ({"addons": ()}, "unexpected"),
        ({"addons": (Counter, PrecisionMixerAddon), "precision": "bf16"}, "precision is 'fp32'"),
    ],
)
def test_incompatible_trainer_is_not_changed(tmp_path, options, message):
    build(tmp_path).save_checkpoint()
    trainer = build(tmp_path, seed_value=1, **options)
    before = trainer._checkpoint_state()
    with pytest.raises(CheckpointError, match=message):
        trainer.load_checkpoint()
    assert equal(before, trainer._checkpoint_state())


def test_failed_restore_is_rolled_back(tmp_path):
    train, _ = loaders()
    source = build(tmp_path)
    source.run(1, train)
    path = source.save_checkpoint()
    state = torch.load(path, weights_only=True)
    # Passes the comparison of types, but the scheduler rejects it after model and optimizer were restored.
    state["scheduler"]["chain"]["total_iters"] = 1
    torch.save(state, path)
    trainer = build(tmp_path, seed_value=1)
    before = trainer._checkpoint_state()
    with pytest.raises(CheckpointError, match="segment lengths"):
        trainer.load_checkpoint()
    assert equal(before, trainer._checkpoint_state())


def test_not_strict_skips_unmatched_addons(tmp_path):
    build(tmp_path).save_checkpoint()
    trainer = build(tmp_path, addons=(), seed_value=1)
    trainer.load_checkpoint(strict=False)

    class New(Counter):
        addon_spec = AddOnSpec("new")

    build(tmp_path, addons=(New,)).load_checkpoint(strict=False)


# Writing


@pytest.mark.parametrize("save_format", ["ckpt", "safetensor"])
def test_failed_writes_keep_previous_files(tmp_path, save_format):
    train, _ = loaders()
    trainer = build(tmp_path, save_format=save_format)
    trainer.save_state()
    trainer.save_checkpoint()
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    assert before.keys() == {f"model.{save_format}", "optimizer.zae", "scheduler.zae", "resume.ckpt"}
    trainer.run(1, train)
    before.update({p.name: p.read_bytes() for p in tmp_path.iterdir()})

    def broken(state, filename, *args, **kwargs):
        with open(filename, "wb") as stream:
            stream.write(b"partial")
        raise OSError("disk full")

    with patch.object(torch, "save", broken), patch("safetensors.torch.save_file", broken):
        for save in (
            trainer.save_checkpoint,
            trainer.save_optimizer,
            trainer.save_scheduler,
            lambda: trainer.save_model(tmp_path / f"model.{save_format}"),
        ):
            with pytest.raises(OSError, match="disk full"):
                save()
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before


def test_unsupported_addon_state_fails_when_saving(tmp_path):
    class Bad(Counter):
        def state_dict(self):
            return {"items": [1, {"callback": print}]}

    trainer = build(tmp_path, addons=(Bad,), checkpoint_every=1)
    with pytest.raises(TypeError, match=r"addons\['counter'\]\['state'\]\['items'\]\[1\]\['callback'\]"):
        trainer.save_checkpoint()
    assert not list(tmp_path.iterdir())


def test_checkpoint_calls_during_a_run_are_rejected(tmp_path):
    train, _ = loaders()
    for method in ("save_checkpoint", "load_checkpoint"):

        class Calls(Counter):
            def on_batch_end(self, trainer, context):
                getattr(trainer, method)()

        with pytest.raises(CheckpointError, match="during a run"):
            build(tmp_path, addons=(Calls,)).run(1, train)


def test_distributed_run_fails_before_training(tmp_path, monkeypatch):
    from zae_engine.trainer.addons import state_manager

    trainer = build(tmp_path, checkpoint_every=1)
    monkeypatch.setattr(state_manager.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(state_manager.dist, "get_world_size", lambda: 2)
    monkeypatch.setattr(state_manager.dist, "get_rank", lambda: 0)
    with pytest.raises(CheckpointError, match="distributed"):
        trainer.run(1, loaders()[0])
    assert trainer.progress_checker.consumed_batches == 0


@pytest.mark.parametrize(
    "options", [{"save_format": "safetensors"}, {"checkpoint_every": -1}, {"checkpoint_every": True}]
)
def test_invalid_options(tmp_path, options):
    with pytest.raises(ValueError):
        build(tmp_path, **options)


# Helpers


def test_snapshot_is_an_independent_plain_copy():
    module = torch.nn.BatchNorm1d(2)
    state = module.state_dict()
    copy = _checkpoint.snapshot(state)
    assert type(copy) is OrderedDict and copy._metadata == state._metadata
    module.weight.data.add_(1)
    assert not torch.equal(copy["weight"], state["weight"])
    assert type(_checkpoint.snapshot({"lr": np.float64(0.5)})["lr"]) is float


def test_cuda_random_state_mismatch_warns_without_failing():
    state = _checkpoint.rng_state([])
    state["cuda"] = [torch.zeros(1, dtype=torch.uint8)]
    with pytest.warns(UserWarning, match="1 CUDA devices, but the trainer uses 0"):
        _checkpoint.set_rng_state(state, [torch.device("cpu")])


@pytest.mark.parametrize("state", [{}, None, {"completed_epochs": 1, "consumed_batches": -1, "optimizer_updates": 0}])
def test_progress_state_is_validated(tmp_path, state):
    progress = build(tmp_path).progress_checker
    with pytest.raises(ValueError):
        progress.load_state_dict(state)
    assert progress.completed_epochs == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA.")
def test_cuda_resume(tmp_path):
    def create(value):
        torch.manual_seed(value)
        model = torch.nn.Sequential(torch.nn.Linear(3, 8), torch.nn.Dropout(0.3), torch.nn.Linear(8, 1))
        return Task.add_on(StateManagerAddon, PrecisionMixerAddon)(
            model,
            torch.device("cuda:0"),
            "train",
            torch.optim.Adam(model.parameters()),
            log_bar=False,
            save_path=str(tmp_path),
            precision="fp16",
        )

    train, valid = loaders()
    source = create(0)
    source.run(1, train, valid)
    source.save_checkpoint()
    resumed = create(1)
    resumed.load_checkpoint()
    assert equal(source._checkpoint_state(), resumed._checkpoint_state())


@pytest.mark.parametrize("fail", [False, True])
def test_partial_epoch_is_not_saved_as_a_checkpoint(tmp_path, fail):
    train, _ = loaders()
    trainer = build(tmp_path, checkpoint_every=1, stop_after_batches=None if fail else 8)
    if fail:
        steps = iter(range(8))
        with patch.object(
            trainer, "train_step", lambda batch: (next(steps), type(trainer).train_step(trainer, batch))[1]
        ):
            with pytest.raises((StopIteration, RuntimeError)):
                trainer.run(2, train)
    else:
        trainer.run(2, train)
    assert trainer.progress_checker.optimizer_updates == 8
    content = (tmp_path / "resume.ckpt").read_bytes()
    if fail:
        trainer.run(1, [])  # an epoch without data does not finish the earlier one
    with pytest.raises(CheckpointError, match="between two epochs"):
        trainer.save_checkpoint()
    assert (tmp_path / "resume.ckpt").read_bytes() == content
    trainer.load_checkpoint()
    trainer.save_checkpoint()
    assert trainer.progress_checker.optimizer_updates == 6


def test_nan_is_never_the_best_loss(tmp_path):
    trainer = build(tmp_path)
    results = [trainer.check_better(0, loss) for loss in (float("nan"), 0.5, float("nan"), 9.0, 0.4)]
    assert results == [False, True, False, False, True] and trainer.loss_buffer == 0.4
    trainer.loss_buffer = float("nan")  # as saved by older versions
    trainer.load_checkpoint(trainer.save_checkpoint())
    assert trainer.loss_buffer == torch.inf


def test_model_can_be_loaded_from_a_checkpoint(tmp_path):
    source, target = build(tmp_path), build(tmp_path, seed_value=5)
    target.apply_weights(source.save_checkpoint())
    for a, b in zip(source.model.state_dict().values(), target.model.state_dict().values()):
        assert torch.equal(a, b)


def test_linked_file_is_written_through(tmp_path):
    trainer = build(tmp_path)
    (tmp_path / "disk").mkdir()
    link = tmp_path / "resume.ckpt"
    try:
        link.symlink_to(tmp_path / "disk" / "real.ckpt")
    except OSError:
        pytest.skip("Links need special permissions on Windows.")
    trainer.save_checkpoint()
    assert link.is_symlink() and [p.name for p in (tmp_path / "disk").iterdir()] == ["real.ckpt"]
