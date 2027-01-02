"""Records of a training for the command zae watch."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from zae_cli.modules.watch import records
from zae_engine.trainer import Trainer
from zae_engine.trainer.addons import MultiGPUAddon, StateManagerAddon, WatchAddon, watch

BATCHES = [torch.ones(4, 2)] * 3


class Task(Trainer):
    act = staticmethod(lambda trainer: None)

    def train_step(self, batch):
        self.act(self)
        return {"loss": self.model(batch).square().mean(), "constant": torch.tensor(2.0), "output": torch.ones(3)}

    test_step = train_step


@pytest.fixture(autouse=True)
def root(tmp_path, monkeypatch):
    for name in ("ZAE_WATCH", "ZAE_WATCH_RUN"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ZAE_WATCH_DIR", str(tmp_path / "records"))
    monkeypatch.setattr(watch, "STATUS_INTERVAL", 0)
    return tmp_path / "records"


def build(*addons, act=None, mode="train", device="cpu", **options):
    cls = type("ActingTask", (Task,), {"act": staticmethod(act)}) if act else Task
    model = torch.nn.Linear(2, 1, bias=False)
    torch.nn.init.ones_(model.weight)
    cls = cls.add_on(*addons) if addons else cls
    return cls(model, device, mode, torch.optim.SGD(model.parameters(), lr=0.01), **options)


def only(root):
    (run,) = records.find_runs(root)
    return run


def test_both_sides_use_the_same_directory(monkeypatch, root):
    assert watch._watch_dir() == records.watch_dir() == root
    monkeypatch.delenv("ZAE_WATCH_DIR")
    assert watch._watch_dir() == records.watch_dir() == Path.home() / ".zae" / "watch"


def test_record_has_the_results_of_every_epoch(root, capsys):
    trainer = build(WatchAddon)
    trainer.metric_on_epoch_end = lambda: {"constant": 5.0, "own": 1.5}
    trainer.run(3, BATCHES, BATCHES)
    run = only(root)
    assert run.state == "finished" and run.completed == 3
    assert run.metrics() == ["loss", "constant", "own"]
    assert list(run.epochs["loss"]["train"]) == list(run.epochs["loss"]["valid"]) == [1, 2, 3]
    assert run.epochs["constant"]["valid"][3] == 5.0 and run.epochs["own"]["train"][1] == 1.5
    # The screen shows the same lines as the training itself.
    assert [line for line in capsys.readouterr().err.splitlines() if line] == run.lines
    assert trainer.stop_reason is None


def test_progress_of_a_new_epoch_starts_at_zero(root):
    """Until the first batch is done, which may take long, the screen must not show the epoch before as progress."""
    seen = []

    def act(trainer):
        (path,) = root.glob("*/status.json")
        status = json.loads(path.read_text())
        if trainer.mode == "train":
            seen.append((status["epoch"], status["batch"], status["batches"]))

    build(WatchAddon, act=act).run(2, BATCHES, BATCHES[:2])
    assert seen == [(1, 0, 0), (1, 1, 3), (1, 2, 3), (2, 0, 3), (2, 1, 3), (2, 2, 3)]


def test_smoke_and_outputs_are_the_same_with_a_record(root, monkeypatch):
    monkeypatch.setenv("ZAE_WATCH", "1")
    trainer = build()
    trainer.smoke(BATCHES, BATCHES)
    assert not root.exists()
    trainer.run(1, BATCHES, BATCHES)
    assert only(root).state == "finished"
    assert "output" not in trainer.log_train and "output" not in trainer.log_test


def test_nothing_is_recorded_without_a_request(root):
    build().run(1, BATCHES)
    assert not root.exists()


def test_environment_records_without_changing_checkpoints(root, monkeypatch, tmp_path):
    monkeypatch.setenv("ZAE_WATCH", "1")
    options = {"save_path": tmp_path / "saved", "checkpoint_every": 1}
    trainer = build(StateManagerAddon, **options)
    trainer.run(1, BATCHES)
    trainer.run(1, BATCHES)  # the same trainer continues its record
    assert only(root).completed == 2
    assert not trainer.addon_state_dict()
    monkeypatch.delenv("ZAE_WATCH")
    other = build(StateManagerAddon, **options)
    other.load_checkpoint()
    assert other.progress_checker.completed_epochs == 2


def test_environment_keeps_nested_runs_possible(root, monkeypatch):
    monkeypatch.setenv("ZAE_WATCH", "1")
    done = []

    def nested(trainer):
        if not done:
            done.append(True)
            trainer.run(1, BATCHES[:1])

    build(act=nested).run(1, BATCHES)
    assert only(root).state == "finished"


def test_resumed_training_replaces_repeated_epochs(root, tmp_path):
    options = {"save_path": tmp_path / "saved", "checkpoint_every": 2}
    build(WatchAddon, StateManagerAddon, **options).run(3, BATCHES)
    resumed = build(WatchAddon, StateManagerAddon, **options)
    resumed.load_checkpoint()
    resumed.run(3, BATCHES)
    run = only(root)
    assert list(run.epochs["loss"]["train"]) == [1, 2, 3, 4, 5] and run.completed == 5


def test_request_stops_the_training(root):
    def act(trainer):
        if trainer.progress_checker.consumed_batches == 4:
            (only(root).path / "stop").touch()

    trainer = build(WatchAddon, act=act)
    trainer.run(5, BATCHES)
    assert trainer.stop_reason == "requested in zae watch" and trainer.progress_checker.consumed_batches == 5
    run = only(root)
    assert run.state == "stopped" and run.completed == 1 and not (run.path / "stop").exists()


def test_error_is_recorded_and_raised(root):
    def act(trainer):
        raise ValueError("private details")

    with pytest.raises(ValueError):
        build(WatchAddon, act=act).run(1, BATCHES)
    run = only(root)
    assert run.state == "failed" and run.end["reason"] == "ValueError"


def test_test_mode_records_its_results(root):
    build(WatchAddon, mode="test").run(1, BATCHES)
    run = only(root)
    assert run.tests == {"loss": 4.0, "constant": 2.0} and run.lines == [
        "Test | test_loss: 4.0000, test_constant: 2.0000"
    ]


@pytest.mark.parametrize("when", ["before", "during"])
def test_problems_with_files_do_not_end_the_training(root, when):
    def act(trainer):
        if when == "during" and trainer.progress_checker.consumed_batches == 1:
            path = only(root).path / "events.jsonl"
            path.unlink()
            path.mkdir()

    if when == "before":
        root.parent.mkdir(exist_ok=True)
        root.write_text("a file")
    trainer = build(WatchAddon, act=act)
    with pytest.warns(UserWarning, match="training continues"):
        trainer.run(3, BATCHES)
    assert trainer.progress_checker.completed_epochs == 3


def test_killed_training_is_noticed(root):
    script = (
        "import os, torch\n"
        "from zae_engine.trainer import Trainer\n"
        "class Task(Trainer):\n"
        "    def train_step(self, batch):\n"
        "        if self.progress_checker.consumed_batches: os._exit(9)\n"
        "        return {'loss': self.model(batch).mean()}\n"
        "    test_step = train_step\n"
        "model = torch.nn.Linear(2, 1)\n"
        "Task(model, 'cpu', 'train', torch.optim.SGD(model.parameters(), 0.1)).run(1, [torch.ones(1, 2)] * 2)\n"
    )
    environment = {**os.environ, "ZAE_WATCH": "1", "PYTHONPATH": os.pathsep.join(os.path.abspath(p) for p in sys.path)}
    assert subprocess.run([sys.executable, "-c", script], env=environment, capture_output=True).returncode == 9
    assert only(root).state == "killed"


def test_live_training_is_not_taken_for_killed(root):
    states = []
    build(WatchAddon, act=lambda trainer: states.append(only(root).state)).run(1, BATCHES)
    assert states == ["running"] * 3


def test_points_within_an_epoch_get_rarer(root, monkeypatch):
    clock = iter(range(0, 100000, 1))
    monkeypatch.setattr(watch.time, "monotonic", lambda: float(next(clock)))
    build(WatchAddon).run(1, BATCHES * 5)
    steps = only(root).steps["loss"]
    assert 2 <= len(steps) <= 15 and max(steps) <= 15


@pytest.mark.skipif(sys.platform == "darwin", reason="Gloo needs a network interface.")
def test_several_processes_write_one_record_and_stop_together(root, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parent))
    import distributed_tasks as tasks
    from torch.utils.data import DataLoader, TensorDataset

    model = torch.nn.Linear(4, 1)
    data = DataLoader(TensorDataset(torch.ones(16, 4), torch.ones(16, 1)), batch_size=2)
    cls = tasks.WatchedTask.add_on(MultiGPUAddon, WatchAddon)
    trainer = cls(model, [torch.device("cpu")] * 2, "train", torch.optim.SGD(model.parameters(), lr=0.01))
    trainer.run(2, data)
    run = only(root)
    assert run.state == "finished" and run.completed == 2 and run.start["stoppable"]
    trainer.request = True
    trainer.run(50, data)
    assert trainer.stop_reason == "requested in zae watch"
    assert only(root).state == "stopped"  # the processes of the second run continue the record


def test_training_continues_without_a_home_directory(monkeypatch):
    def unknown(*_):
        raise RuntimeError("Could not determine home directory.")

    monkeypatch.delenv("ZAE_WATCH_DIR", raising=False)
    monkeypatch.delenv("ZAE_WATCH_RUN", raising=False)
    monkeypatch.setenv("ZAE_WATCH", "1")
    monkeypatch.setattr(Path, "home", unknown)
    model = torch.nn.Linear(2, 1)
    trainer = Task(model, "cpu", "train", torch.optim.SGD(model.parameters(), lr=0.1), log_bar=False)
    with pytest.warns(UserWarning, match="home directory.*training continues"):
        trainer.run(1, [torch.ones(4, 2)])
    assert trainer.progress_checker.completed_epochs == 1


def test_recorders_may_change_when_a_training_is_resumed(tmp_path):
    def build(*addons, **options):
        model = torch.nn.Linear(2, 1)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        cls = Task.add_on(StateManagerAddon, *addons)
        return cls(model, "cpu", "train", optimizer, log_bar=False, save_path=str(tmp_path), **options)

    first = build(WatchAddon, watch_dir=tmp_path / "records")
    first.run(1, [torch.ones(4, 2)])
    first.save_checkpoint()
    second = build()
    second.load_checkpoint()
    assert second.progress_checker.completed_epochs == 1
    # The same in the other direction, with a recorder that has been used before.
    second.save_checkpoint()
    first.load_checkpoint()

    states = {name: {"version": 1, "state": {"run_id": "a"}} for name in ("zae.mlflow_logger", "zae.wandb_logger")}
    second.load_addon_state_dict(states)
    with pytest.raises(ValueError, match="unexpected: .'own'."):
        second.load_addon_state_dict({**states, "own": {"version": 1, "state": {"a": 1}}})
