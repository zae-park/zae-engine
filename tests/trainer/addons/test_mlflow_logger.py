"""MLflow logging into a real tracking store in a file. Only the broken connections are simulated."""

import io
import pickle
import os
import sys
import threading
import warnings

import pytest
import torch

from zae_engine.trainer import Trainer
from zae_engine.trainer.addons import AddOnSpec, HookResult, LifecycleAddon, MLflowLoggerAddon, StateManagerAddon
from zae_engine.trainer.addons import mlflow_logger

BATCH = {"x": torch.ones(2, 1)}


class Task(Trainer):
    act = staticmethod(lambda trainer: None)
    extra = {}

    def train_step(self, batch):
        self.act(self)
        # The output has several values and must not reach the logger.
        return {"loss": self.model(batch["x"]).square().mean(), "acc": 0.5, "output": batch["x"], **self.extra}

    def test_step(self, batch):
        return {"loss": torch.tensor(3.0)}

    def metric_on_epoch_end(self):
        return {"score": 0.25}


def make(*addons, act=None, extra=None, settings=None, **options):
    cls = type("ActingTask", (Task,), {"act": staticmethod(act or Task.act), "extra": extra or {}})
    model = torch.nn.Linear(1, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    cls = cls.add_on(*(addons or (MLflowLoggerAddon,)))
    trainer = cls(model=model, device="cpu", mode="train", optimizer=optimizer, log_bar=False, **options)
    if settings:
        trainer.set_mlflow(**settings)
    return trainer


def test_missing_package(monkeypatch):
    monkeypatch.setitem(sys.modules, "mlflow", None)
    with pytest.raises(ImportError, match=r"zae-engine\[mlflow\]"):
        make()


@pytest.mark.parametrize(
    "name, expected",
    [
        ("epoch/valid_loss", "epoch/valid_loss"),
        ("acc@1", "acc_1"),
        ("f1(macro) 2.0-x", "f1_macro_ 2.0-x"),
        ("정확도", "정확도"),
        ("a:b", "a_b"),
        ("a//b", "a__b"),
        ("/x", "_x"),
        ("../x", "_x"),
        (".", "_"),
        ("", "_"),
        ("x" * 300, "x" * 250),
    ],
)
def test_names(name, expected):
    assert mlflow_logger._name(name) == expected


@pytest.fixture
def mlflow(tmp_path, monkeypatch):
    for name in ("MLFLOW_TRACKING_URI", "MLFLOW_RUN_ID", "MLFLOW_EXPERIMENT_NAME", "MLFLOW_EXPERIMENT_ID"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MLFLOW_DISABLE_TELEMETRY", "true")
    mlflow = pytest.importorskip("mlflow", reason="Requires the mlflow extra.")
    monkeypatch.setattr(mlflow_logger, "INTERVAL", 0.05)
    monkeypatch.setattr(mlflow_logger, "RETRY", 0.05)
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'mlflow.db'}")
    yield mlflow
    assert mlflow.active_run() is None
    mlflow.set_tracking_uri(None)


def runs(mlflow):
    """All runs, the oldest first."""
    return mlflow.search_runs(search_all_experiments=True, output_format="list")[::-1]


def history(mlflow, run, name):
    return [(m.step, m.value) for m in mlflow.MlflowClient().get_metric_history(run.info.run_id, name)]


def test_batches_epochs_and_settings_are_logged(mlflow):
    make(settings={"experiment": "e", "run_name": "r", "hparams": {"lr": 0.5, "layers@1": 3}}).run(
        2, [BATCH] * 3, [BATCH]
    )
    (run,) = runs(mlflow)
    assert run.info.status == "FINISHED" and run.info.run_name == "r" and "stop_reason" not in run.data.tags
    assert run.data.params == {"model": "Linear", "optimizer": "SGD", "lr": "0.5", "layers_1": "3"}
    assert mlflow.get_experiment(run.info.experiment_id).name == "e"
    assert run.data.metrics.keys() == {
        "loss", "acc", "valid_loss", "epoch/loss", "epoch/train_loss", "epoch/train_acc", "epoch/valid_loss",
        "epoch/train_score", "epoch/valid_score",
    }  # fmt: skip
    assert history(mlflow, run, "acc") == [(i, 0.5) for i in (1, 2, 3, 5, 6, 7)]
    assert history(mlflow, run, "valid_loss") == [(4, 3.0), (8, 3.0)]
    losses = [value for _, value in history(mlflow, run, "loss")]
    means = history(mlflow, run, "epoch/train_loss")
    assert [step for step, _ in means] == [1, 2]
    assert [value for _, value in means] == pytest.approx([sum(losses[:3]) / 3, sum(losses[3:]) / 3])
    assert history(mlflow, run, "epoch/valid_loss") == [(1, 3.0), (2, 3.0)]


def test_experiment_is_only_for_this_trainer(mlflow):
    for name in ("one", "two", "one", None):
        make(settings={"experiment": name}).run(1, [BATCH])
    names = [mlflow.get_experiment(run.info.experiment_id).name for run in runs(mlflow)]
    assert names == ["one", "two", "one", "Default"]


def test_settings_can_be_given_in_several_calls(mlflow):
    trainer = make(settings={"experiment": "e"})
    trainer.set_mlflow(run_name="r")
    trainer.run(1, [BATCH])
    (run,) = runs(mlflow)
    assert mlflow.get_experiment(run.info.experiment_id).name == "e" and run.info.run_name == "r"
    with pytest.raises(TypeError, match="project"):
        trainer.set_mlflow(project="p")
    with pytest.raises(TypeError, match="experiment"):
        make(experiment="e")  # Trainer has the same arguments as without the add-on


def test_method_of_the_user_is_not_hidden():
    with pytest.raises(ValueError, match="already has the methods .'set_mlflow'."):
        type("Own", (Task,), {"set_mlflow": lambda self: None}).add_on(MLflowLoggerAddon)


def test_works_without_settings(mlflow):
    from torch.utils.data import DataLoader

    trainer = make()
    trainer.scheduler = torch.optim.lr_scheduler.StepLR(trainer.optimizer, 1, 0.1)
    trainer.run(2, DataLoader([BATCH["x"][0]] * 8, batch_size=4, collate_fn=lambda x: {"x": torch.stack(x)}))
    (run,) = runs(mlflow)
    assert run.info.status == "FINISHED"
    assert run.data.params == {"model": "Linear", "optimizer": "SGD", "lr": "0.1", "batch_size": "4"}
    # The rate has changed since, but that is no mistake of the user.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        trainer.run(1, [BATCH])


def test_long_trainings_log_means(mlflow, monkeypatch):
    monkeypatch.setattr(mlflow_logger, "DENSE", 4)
    values = iter(range(20))
    trainer = make()
    trainer.train_step = lambda batch: {"loss": trainer.model(batch["x"]).mean(), "n": float(next(values))}
    trainer.run(2, [BATCH] * 7, [BATCH] * 2)
    (run,) = runs(mlflow)
    # Every batch up to the 4th, then 2 and 3 together. The rest of an epoch is not mixed with validation or the next.
    assert history(mlflow, run, "n")[:6] == [(1, 0.0), (2, 1.0), (3, 2.0), (4, 3.0), (6, 4.5), (7, 6.0)]
    assert history(mlflow, run, "n")[6:] == [(12, 8.0), (16, 11.5)]
    assert history(mlflow, run, "valid_loss") == [(9, 3.0), (18, 3.0)]
    assert history(mlflow, run, "epoch/train_n") == [(1, 3.0), (2, 10.0)]


def test_separate_test_gives_its_mean(mlflow):
    trainer = make()
    trainer.toggle("test")
    trainer.run(1, [BATCH] * 2)
    metrics = runs(mlflow)[0].data.metrics
    assert metrics["test_loss"] == metrics["epoch/test_loss"] == 3.0 and metrics["epoch/test_score"] == 0.25


def test_names_that_mlflow_refuses(mlflow):
    make(extra={"acc@1": 0.75}).run(1, [BATCH])
    metrics = runs(mlflow)[0].data.metrics
    assert metrics["acc_1"] == metrics["epoch/train_acc_1"] == 0.75


@pytest.mark.parametrize("error, status", [(RuntimeError("step"), "FAILED"), (KeyboardInterrupt(), "KILLED")])
def test_failed_training_and_a_later_one(mlflow, error, status):
    def act(trainer):
        if error is not None:
            raise error

    trainer = make(act=act)
    with pytest.raises(type(error)):
        trainer.run(1, [BATCH])
    assert runs(mlflow)[0].info.status == status
    error = None
    trainer.run(1, [BATCH])
    assert [run.info.status for run in runs(mlflow)] == ["FINISHED"]


def test_stop_reason_belongs_to_the_last_training(mlflow):
    class Stop(LifecycleAddon):
        addon_spec = AddOnSpec("stop")
        active = True

        def on_batch_end(self, trainer, context):
            return HookResult(stop="enough") if Stop.active else None

    trainer = make(MLflowLoggerAddon, Stop)
    trainer.run(3, [BATCH] * 2)
    (run,) = runs(mlflow)
    assert run.data.tags["stop_reason"] == "enough" and run.info.status == "FINISHED"
    Stop.active = False
    trainer.run(1, [BATCH])
    assert "stop_reason" not in runs(mlflow)[0].data.tags


def test_checkpoint_continues_the_run(mlflow, tmp_path):
    addons, path = (StateManagerAddon, MLflowLoggerAddon), str(tmp_path / "save")
    make(*addons, settings={"hparams": {"layers": 1}}, save_path=path, checkpoint_every=1).run(1, [BATCH])
    resumed = make(*addons, settings={"hparams": {"layers": 2, "more": 1}}, save_path=path)
    resumed.load_checkpoint()
    with pytest.warns(UserWarning, match="first values of .'layers'."):
        resumed.run(1, [BATCH])
    (run,) = runs(mlflow)
    assert (run.data.params["layers"], run.data.params["more"]) == ("1", "1")
    assert history(mlflow, run, "epoch/train_acc") == [(1, 0.5), (2, 0.5)]


@pytest.mark.parametrize("deleted", [True, False])
def test_checkpoint_of_a_run_that_is_gone(mlflow, tmp_path, deleted):
    trainer = make()
    trainer.run(1, [BATCH])
    if deleted:
        mlflow.delete_run(runs(mlflow)[0].info.run_id)
    else:
        mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'other.db'}")
    with pytest.warns(UserWarning, match="A new one starts"):
        trainer.run(1, [BATCH])
    assert history(mlflow, runs(mlflow)[0], "epoch/train_acc") == [(2, 0.5)]


def test_failed_start_leaves_no_open_run(mlflow, monkeypatch):
    def refuse(self, *args, **kwargs):
        raise mlflow.MlflowException("refused")

    with monkeypatch.context() as patch:
        patch.setattr(mlflow.MlflowClient, "log_batch", refuse)
        with pytest.raises(mlflow.MlflowException, match="refused"):
            make().run(1, [BATCH])
    assert runs(mlflow)[0].info.status == "FAILED"


def test_active_run_of_the_user_stays_open(mlflow):
    with mlflow.start_run() as mine:
        make().run(1, [BATCH])
        assert mlflow.active_run().info.run_id == mine.info.run_id
        assert mlflow.get_run(mine.info.run_id).info.status == "RUNNING"
    assert runs(mlflow)[0].data.metrics["acc"] == 0.5


def test_steps_can_use_mlflow(mlflow):
    make(act=lambda trainer: mlflow.set_tag("mine", "yes")).run(1, [BATCH])
    assert [run.data.tags["mine"] for run in runs(mlflow)] == ["yes"]


def test_step_that_ends_the_run(mlflow):
    make(act=lambda trainer: mlflow.end_run()).run(1, [BATCH])
    (run,) = runs(mlflow)
    assert run.info.status == "FINISHED" and run.data.metrics["epoch/train_acc"] == 0.5


def test_only_rank_zero_logs(mlflow, monkeypatch):
    from zae_engine.trainer import _lifecycle

    monkeypatch.setattr(_lifecycle.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(_lifecycle.dist, "get_rank", lambda: 1)
    monkeypatch.setattr(_lifecycle.dist, "get_world_size", lambda: 2)
    make().run(1, [BATCH])
    assert not runs(mlflow)


def test_smoke_logs_nothing(mlflow):
    trainer = make()
    trainer.smoke([BATCH] * 3, [BATCH])
    assert not runs(mlflow)


@pytest.fixture
def broken(mlflow, monkeypatch):
    """Requests with values fail as long as ``broken.on`` is set."""
    original, state = mlflow.MlflowClient.log_batch, threading.Event()
    state.code = "INTERNAL_ERROR"

    def log_batch(self, run_id, metrics=(), **kwargs):
        if state.is_set() and metrics:
            error = mlflow.MlflowException("no connection")
            error.error_code = state.code
            raise error
        return original(self, run_id, metrics=metrics, **kwargs)

    monkeypatch.setattr(mlflow.MlflowClient, "log_batch", log_batch)
    state.set()
    return state


def wait_for(condition):
    for _ in range(200):
        if condition():
            return
        threading.Event().wait(0.05)
    raise AssertionError("The thread did not act in time.")


def test_values_are_sent_after_an_outage(mlflow, broken):
    def act(trainer):
        sender = dict(trainer._lifecycle_addons)["zae.mlflow_logger"]._sender
        if trainer.progress_checker.consumed_batches == 1:
            wait_for(lambda: sender.problem is not None)
        if trainer.progress_checker.consumed_batches == 3:
            broken.clear()

    with pytest.warns(UserWarning, match="no connection.*The training continues") as caught:
        make(act=act).run(1, [BATCH] * 5)
    assert len(caught) == 1
    (run,) = runs(mlflow)
    assert history(mlflow, run, "acc") == [(i, 0.5) for i in range(1, 6)] and run.info.status == "FINISHED"


def test_lasting_outage_does_not_end_the_training(mlflow, broken, monkeypatch):
    monkeypatch.setattr(mlflow_logger, "PATIENCE", 0.5)
    trainer = make()
    with pytest.warns(UserWarning, match=r"\d+ values are missing in the MLflow run"):
        trainer.run(2, [BATCH] * 2)
    assert trainer.progress_checker.completed_epochs == 2


def test_refused_values_do_not_block_later_ones(mlflow, broken):
    broken.code = "INVALID_PARAMETER_VALUE"

    def act(trainer):
        sender = dict(trainer._lifecycle_addons)["zae.mlflow_logger"]._sender
        if trainer.progress_checker.consumed_batches == 1:
            wait_for(lambda: sender.lost)
            broken.clear()

    with pytest.warns(UserWarning, match="values are missing"):
        make(act=act).run(1, [BATCH] * 3)
    assert history(mlflow, runs(mlflow)[0], "acc") == [(2, 0.5), (3, 0.5)]


def test_waiting_values_have_a_limit(mlflow, broken, monkeypatch):
    monkeypatch.setattr(mlflow_logger, "CAPACITY", 10)
    with mlflow.start_run() as run:
        sender = mlflow_logger._Sender(mlflow.MlflowClient(), run.info.run_id)
        for step in range(50):
            sender.put({"x": 1.0}, step)
        assert len(sender._waiting) <= 10
        broken.clear()
        assert sender.close()
    assert history(mlflow, run, "x")[-1] == (49, 1.0) and sender.lost >= 30


def test_console_that_cannot_show_the_address(mlflow, monkeypatch):
    """With a server, MLflow prints an emoji before it ends a run."""
    from mlflow.tracking._tracking_service.client import TrackingServiceClient
    from mlflow.environment_variables import MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT

    def log_url(self, run_id):
        if not MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT.get():
            io.TextIOWrapper(io.BytesIO(), encoding="cp949").write("\N{RUNNER}")

    monkeypatch.setattr(TrackingServiceClient, "_log_url", log_url)
    make().run(1, [BATCH])
    assert runs(mlflow)[0].info.status == "FINISHED"


def test_cleanup_from_another_thread(mlflow):
    """A stuck distributed training is ended by another thread, for which MLflow has no active run."""
    found = []

    def act(trainer):
        thread = threading.Thread(target=lambda: trainer._run_state.abandon(RuntimeError("stuck")))
        thread.start()
        thread.join()
        found.append(runs(mlflow)[0].info.status)

    make(act=act).run(1, [BATCH])
    assert found == ["FAILED"]
    mlflow.end_run("FAILED")


def test_trainer_can_be_pickled_after_a_run(mlflow):
    trainer = make()
    trainer.run(1, [BATCH])
    addon = dict(trainer._lifecycle_addons)["zae.mlflow_logger"]
    assert pickle.loads(pickle.dumps(addon)).run_id == addon.run_id


def test_unreachable_server_is_reported_soon(mlflow, monkeypatch):
    monkeypatch.delenv("MLFLOW_HTTP_REQUEST_MAX_RETRIES", raising=False)
    monkeypatch.setenv("MLFLOW_HTTP_REQUEST_TIMEOUT", "7")  # the choice of the user stays
    seen = {}

    def refuse(self, module):
        seen.update({n: os.environ.get(f"MLFLOW_HTTP_REQUEST_{n}") for n in ("MAX_RETRIES", "TIMEOUT")})
        raise mlflow.MlflowException("no connection")

    monkeypatch.setattr(MLflowLoggerAddon, "_open", refuse)
    before = mlflow.get_tracking_uri()
    try:
        trainer = make(settings={"tracking_uri": "http://me:secret@localhost:9"})
        with pytest.raises(mlflow.MlflowException, match="no connection") as error:
            trainer.run(1, [BATCH])
    finally:
        mlflow.set_tracking_uri(before)
    assert seen == {"MAX_RETRIES": "2", "TIMEOUT": "7"} and "MLFLOW_HTTP_REQUEST_MAX_RETRIES" not in os.environ
    (note,) = error.value.__notes__
    assert "http://localhost:9. " in note and "secret" not in note
