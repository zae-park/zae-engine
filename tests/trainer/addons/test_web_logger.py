"""W&B logging against a stand-in client. The last test uses the real package offline, if installed."""

import importlib.util
import sys
from types import SimpleNamespace

import pytest
import torch

from zae_engine.trainer import Trainer
from zae_engine.trainer.addons import AddOnSpec, HookResult, LifecycleAddon, MLflowLoggerAddon
from zae_engine.trainer.addons import StateManagerAddon, WandBLoggerAddon

BATCH = {"x": torch.ones(2, 1)}


class FakeRun:
    def __init__(self, client, params):
        self.client, self.params = client, params
        self.id = params.get("id", f"run{len(client.runs)}")
        self.logged, self.summary, self.exit_code = [], {}, None

    def log(self, values):
        assert self.exit_code is None
        self.logged.append(values)

    def finish(self, exit_code=0):
        assert self.exit_code is None
        self.exit_code, self.client.run = exit_code, None


class FakeClient:
    def __init__(self):
        self.runs, self.run = [], None

    def init(self, **params):
        self.run = FakeRun(self, params)
        self.runs.append(self.run)
        return self.run


@pytest.fixture
def client(monkeypatch):
    client = FakeClient()
    monkeypatch.setitem(sys.modules, "wandb", client)
    return client


class Task(Trainer):
    error = None

    def train_step(self, batch):
        if self.error:
            raise self.error
        # The output has several values and must not reach the logger.
        return {"loss": self.model(batch["x"]).square().mean(), "acc": 0.5, "output": batch["x"]}

    def test_step(self, batch):
        return {"loss": torch.tensor(3.0)}

    def metric_on_epoch_end(self):
        return {"score": 0.25}


CONFIG = {"wandb": {"project": "p"}}


def make(*addons, web_logger=CONFIG, **kwargs):
    model = torch.nn.Linear(1, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    cls = Task.add_on(*(addons or (WandBLoggerAddon,)))
    return cls(model, torch.device("cpu"), "train", optimizer, log_bar=False, web_logger=web_logger, **kwargs)


def test_batches_and_epochs_are_logged_and_the_run_is_closed(client):
    trainer = make()
    assert not client.runs
    trainer.run(1, [BATCH], [BATCH])
    (run,) = client.runs
    assert run.params == {"project": "p"} and trainer.web_logger is run
    train, valid, epoch = run.logged
    assert train.keys() == {"loss", "acc"} and valid == {"valid_loss": 3.0}
    assert epoch == {"epoch": 1, "epoch/loss": 3.0, "epoch/train_score": 0.25, "epoch/valid_score": 0.25}
    assert run.exit_code == 0 and run.summary == {}


def test_settings_by_method(client):
    trainer = make(web_logger=None)
    trainer.run(1, [BATCH])
    assert not client.runs
    trainer.set_wandb(project="p")
    trainer.set_wandb(name="n")
    trainer.run(1, [BATCH])
    assert client.runs[0].params == {"project": "p", "name": "n"}


def test_method_changes_the_settings_of_the_argument(client):
    trainer = make(web_logger={"wandb": {"project": "p", "name": "n"}})
    trainer.set_wandb(project="q")
    trainer.run(1, [BATCH])
    assert client.runs[0].params == {"project": "q", "name": "n"} and CONFIG == {"wandb": {"project": "p"}}


def test_method_reports_a_missing_package(monkeypatch):
    monkeypatch.setitem(sys.modules, "wandb", None)
    with pytest.raises(ImportError, match=r"zae-engine\[web_log\]"):
        make(web_logger=None).set_wandb(project="p")


def test_method_of_the_user_stays(client):
    own = type("Own", (Task,), {"set_wandb": lambda self: "mine"})
    model = torch.nn.Linear(1, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    trainer = own.add_on(WandBLoggerAddon)(model, "cpu", "train", optimizer, log_bar=False, web_logger=CONFIG)
    assert trainer.set_wandb() == "mine"
    trainer.run(1, [BATCH])
    assert client.runs[0].params == CONFIG["wandb"]


def test_both_loggers_together(client):
    cls = Task.add_on(WandBLoggerAddon, MLflowLoggerAddon)
    assert callable(cls.set_wandb) and callable(cls.set_mlflow)
    assert not hasattr(Task, "set_wandb") and not hasattr(Task.add_on(WandBLoggerAddon), "set_mlflow")


def test_separate_test_keeps_its_name(client):
    trainer = make()
    trainer.toggle("test")
    trainer.run(1, [BATCH])
    assert client.runs[0].logged == [{"test_loss": 3.0}]


@pytest.mark.parametrize("error", [RuntimeError("step"), KeyboardInterrupt()])
def test_failed_training_closes_the_run_as_failed(client, error):
    trainer = make()
    trainer.error = error
    with pytest.raises(type(error)):
        trainer.run(1, [BATCH])
    assert client.runs[0].exit_code == 1
    trainer.error = None
    trainer.run(1, [BATCH])
    assert client.runs[1].exit_code == 0


def test_stop_reason_is_recorded(client):
    class Stop(LifecycleAddon):
        addon_spec = AddOnSpec("stop")

        def on_batch_end(self, trainer, context):
            return HookResult(stop="enough")

    make(WandBLoggerAddon, Stop).run(3, [BATCH, BATCH])
    assert client.runs[0].summary == {"stop_reason": "enough"} and client.runs[0].exit_code == 0


def test_later_runs_continue_the_same_wandb_run(client):
    trainer = make()
    trainer.run(1, [BATCH])
    trainer.run(1, [BATCH])
    assert client.runs[1].params == {"project": "p", "id": "run0", "resume": "allow"}
    assert CONFIG == {"wandb": {"project": "p"}}


def test_user_settings_for_id_and_resume_win(client):
    trainer = make(web_logger={"wandb": {"id": "mine", "resume": "must"}})
    trainer.run(1, [BATCH])
    trainer.run(1, [BATCH])
    assert [run.params for run in client.runs] == [{"id": "mine", "resume": "must"}] * 2


def test_checkpoint_continues_the_same_wandb_run(client, tmp_path):
    addons = (StateManagerAddon, WandBLoggerAddon)
    make(*addons, save_path=str(tmp_path), checkpoint_every=1).run(1, [BATCH])
    resumed = make(*addons, save_path=str(tmp_path))
    resumed.load_checkpoint()
    resumed.run(1, [BATCH])
    assert client.runs[1].params["id"] == "run0"


def test_active_run_of_the_user_is_not_closed(client):
    own = client.init(project="own")
    make().run(1, [BATCH])
    assert client.runs == [own] and own.exit_code is None and own.logged


def test_only_rank_zero_logs(client, monkeypatch):
    from zae_engine.trainer import _lifecycle

    monkeypatch.setattr(_lifecycle.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(_lifecycle.dist, "get_rank", lambda: 1)
    monkeypatch.setattr(_lifecycle.dist, "get_world_size", lambda: 2)
    make().run(1, [BATCH])
    assert not client.runs


def test_missing_configuration_and_package(monkeypatch):
    monkeypatch.setitem(sys.modules, "wandb", None)
    make(web_logger=None).run(1, [BATCH])
    make(web_logger={}).run(1, [BATCH])
    with pytest.raises(ImportError, match=r"zae-engine\[web_log\]"):
        make()
    with pytest.raises(ValueError, match="neptune"):
        make(web_logger={"wandb": {}, "neptune": {}})


@pytest.mark.skipif(importlib.util.find_spec("wandb") is None, reason="Requires the web_log extra.")
def test_real_client_offline(tmp_path):
    import wandb

    seen = []

    class Reader(LifecycleAddon):
        """Reads the summary just before the run is closed, as wandb hides it afterwards."""

        addon_spec = AddOnSpec("reader", after={"zae.wandb_logger"})

        def cleanup(self, trainer, context):
            seen.append(dict(trainer.web_logger.summary))

    settings = {"project": "zae-test", "mode": "offline", "dir": str(tmp_path)}
    trainer = make(WandBLoggerAddon, Reader, web_logger={"wandb": settings})
    trainer.run(2, [BATCH], [BATCH])
    run = trainer.web_logger
    assert wandb.run is None
    assert {k: seen[0][k] for k in ("epoch", "valid_loss", "epoch/loss")} == {
        "epoch": 2,
        "valid_loss": 3.0,
        "epoch/loss": 3.0,
    }
    trainer.run(1, [BATCH])
    assert seen[1]["epoch"] == 3 and "valid_loss" not in seen[1]
    assert trainer.web_logger is not run and trainer.web_logger.id == run.id
    assert list(tmp_path.glob("wandb/offline-run-*"))


@pytest.mark.parametrize(
    "extra", [{}, {"resume": "never"}, {"fork_from": "old?_step=1"}, {"resume_from": "mine?_step=1"}]
)
def test_later_runs_with_an_id_of_the_user_continue(client, extra):
    trainer = make(web_logger={"wandb": {"id": "mine", **extra}})
    trainer.run(1, [BATCH])
    trainer.run(1, [BATCH])
    assert [run.params for run in client.runs] == [{"id": "mine", **extra}, {"id": "mine", "resume": "allow"}]
