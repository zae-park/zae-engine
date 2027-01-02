import os
import posixpath
import re
import threading
import time
import warnings
from collections import deque
from contextlib import contextmanager
from functools import lru_cache
from typing import Any, Dict, Optional
from urllib.parse import urlsplit

from .._lifecycle import AddOnSpec, _scalars
from .core import LifecycleAddon
from .watch import _Mean

INTERVAL = 1.0  # seconds between two transfers of values
RETRY = 10.0  # seconds until the next try after a failed transfer
PATIENCE = 60.0  # seconds without any progress until the values left at the end of a run are given up
CAPACITY = 200_000  # values that wait for a server at most, about 40 MB
DENSE = 1000  # batches until the means of 2 batches are logged, and so on
_BATCH = 1000  # limit of MLflow for one request
# Errors that the same values would cause again.
_PERMANENT = {"INVALID_PARAMETER_VALUE", "RESOURCE_DOES_NOT_EXIST", "PERMISSION_DENIED", "BAD_REQUEST"}


@lru_cache(maxsize=4096)
def _name(name: str) -> str:
    """A name that MLflow accepts on every platform. One bad name would reject all values of a request."""
    name = re.sub(r"[^\w./\- ]", "_", name)[:250]
    normal = posixpath.normpath(name)
    if normal != name or normal.startswith(("/", "..")) or normal == ".":
        name = name.replace("/", "_").strip(".") or "_"
    return name


@contextmanager
def _environment(**values):
    """Set environment variables for a moment."""
    before = {name: os.environ.get(name) for name in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for name, value in before.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


class _Sender:
    """
    Sends values from a thread, so that training waits neither for a file nor for a server.

    Values wait in main memory while a server cannot be reached. Beyond CAPACITY, the oldest are lost.
    """

    def __init__(self, client, run_id: str):
        self.client, self.run_id = client, run_id
        self.lost = 0
        self.params: Dict[str, Any] = {}  # sent once
        self.problem: Optional[str] = None
        self._waiting, self._changed = deque(), threading.Condition()
        self._closing = self._abandoned = self._failing = False
        self._progress = 0.0
        self._thread = threading.Thread(target=self._work, name="zae-mlflow", daemon=True)
        self._thread.start()

    def put(self, values: Dict[str, float], step: int) -> None:
        now = int(time.time() * 1000)
        with self._changed:
            self._waiting.extend((name, value, now, step) for name, value in values.items())
            while len(self._waiting) > CAPACITY:
                self._waiting.popleft()
                self.lost += 1

    def _work(self):
        while True:
            with self._changed:
                # While closing, there is nothing to wait for, except after a failure.
                self._changed.wait_for(
                    lambda: self._abandoned or (self._closing and not self._failing),
                    timeout=RETRY if self._failing else INTERVAL,
                )
            self._failing = not self._send_all()
            if self._abandoned or (self._closing and not self._failing and not self._waiting and not self.params):
                return

    def _send_all(self) -> bool:
        from mlflow.entities import Metric, Param

        if self.params:
            try:
                self.client.log_batch(self.run_id, params=[Param(k, str(v)) for k, v in self.params.items()])
            except Exception as e:
                if getattr(e, "error_code", None) not in _PERMANENT:
                    self.problem = repr(e)
                    return False
            self.params = {}
        while not self._abandoned:
            with self._changed:
                part = [self._waiting.popleft() for _ in range(min(_BATCH, len(self._waiting)))]
            if not part:
                break
            try:
                self.client.log_batch(self.run_id, metrics=[Metric(_name(n), v, t, s) for n, v, t, s in part])
            except Exception as e:
                self.problem = repr(e)
                if getattr(e, "error_code", None) not in _PERMANENT:
                    with self._changed:
                        self._waiting.extendleft(reversed(part))
                    return False
                with self._changed:
                    self.lost += len(part)
            self._progress = time.monotonic()
        return True

    def close(self) -> bool:
        """Send the rest. False if the server did not answer."""
        self._progress = time.monotonic()
        try:
            with self._changed:
                self._closing = True
                self._changed.notify_all()
            while self._thread.is_alive() and time.monotonic() - self._progress < PATIENCE:
                self._thread.join(0.1)
        finally:
            self._abandoned = True
        done = not self._thread.is_alive()
        if not done:
            self.lost += max(1, len(self._waiting))
        return done


class MLflowLoggerAddon(LifecycleAddon):
    """
    Add-on that logs a training to MLflow, on this computer or on a server.

    Trainer takes no further arguments. It gets the method ``set_mlflow`` for the settings of MLflow, all of them optional.

    Notes
    -----
    - Requires the mlflow extra: ``pip install "zae-engine[mlflow]"``.
    - The MLflow run opens when Trainer.run starts and closes when it ends, as failed after an error. It is the active
      run of MLflow in between, so that functions such as ``mlflow.log_artifact`` work in your steps.
    - Values of training batches keep their names, those of validation batches get the prefix ``valid_``, and those of
      the separate test mode ``test_``. Their step is the number of processed batches, including validation.
    - ``epoch/train_loss``, ``epoch/valid_loss`` and so on are the means of an epoch and the results of
      metric_on_epoch_end. Their step is the epoch. The test mode gives ``epoch/test_loss``.
    - Every batch is logged up to the 1000th, then the mean of 2 batches up to the 2000th, and so on. So long trainings
      need little space. The means of an epoch always cover all batches.
    - Characters that MLflow does not allow in names, as in ``acc@1``, become ``_``.
    - Values are sent in the background about once per second. Without a connection, training continues, and the values
      are sent later. If that is not possible until the end of the run, a warning says how many are missing.
    - Later calls of Trainer.run and training resumed from a checkpoint continue the same MLflow run. MLflow cannot
      delete values, so steps that are repeated after a resume have both.
    - An MLflow run that was already active is used but not closed.
    - In distributed training only rank 0 logs.

    Examples
    --------
    >>> import mlflow, tempfile, torch
    >>> from zae_engine.trainer import Trainer
    >>> from zae_engine.trainer.addons import MLflowLoggerAddon
    >>> class Task(Trainer):
    ...     def train_step(self, batch):
    ...         return {"loss": self.model(batch).square().mean()}
    ...
    ...     def test_step(self, batch):
    ...         return self.train_step(batch)
    ...
    >>> model = torch.nn.Linear(2, 1)
    >>> optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    >>> folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
    >>> trainer = Task.add_on(MLflowLoggerAddon)(model=model, device="cpu", mode="train", optimizer=optimizer)
    >>> trainer.set_mlflow(experiment="demo", tracking_uri=f"sqlite:///{folder.name}/mlflow.db")
    >>> trainer.run(n_epoch=2, loader=[torch.ones(4, 2)] * 3)
    >>> run = mlflow.last_active_run()
    >>> run.data.params
    {'model': 'Linear', 'optimizer': 'SGD', 'lr': '0.1'}
    >>> sorted(run.data.metrics)
    ['epoch/loss', 'epoch/train_loss', 'loss']
    """

    addon_spec = AddOnSpec("zae.mlflow_logger")
    _trainer_methods = ("set_mlflow",)

    def __init__(self):
        self.experiment = self.run_name = self.tracking_uri = None
        self.hparams: Dict[str, Any] = {}
        self.run_id: Optional[str] = None
        self._client()  # report a missing package before training
        self._reset()

    def set_mlflow(
        self,
        *,
        experiment: Optional[str] = None,
        run_name: Optional[str] = None,
        hparams: Optional[Dict[str, Any]] = None,
        tracking_uri: Optional[str] = None,
    ) -> None:
        """
        Change settings of MLflow. Call it on the trainer, before run. What is left out stays as it is.

        Parameters
        ----------
        experiment : str, optional
            Name of the MLflow experiment, which groups the runs of one project.
        run_name : str, optional
            Name of this training. MLflow invents one by default.
        hparams : dict, optional
            More values to show beside the results. The class of the model, the optimizer, the learning rate and the
            batch size are logged without it.
        tracking_uri : str, optional
            Address of an MLflow server, such as ``"http://host:5000"``. Default is the environment variable
            MLFLOW_TRACKING_URI, or else the file mlflow.db in the current directory. MLflow has one address for the
            whole program, so it also applies to trainers that you run later without an address of their own.

        Notes
        -----
        The experiment and the name are those of a new MLflow run. A training that continues a run keeps them.
        """
        self.experiment = self.experiment if experiment is None else experiment
        self.run_name = self.run_name if run_name is None else run_name
        self.tracking_uri = self.tracking_uri if tracking_uri is None else tracking_uri
        if hparams is not None:
            self.hparams = {_name(str(name)): value for name, value in hparams.items()}

    def _reset(self):
        self._sender: Optional[_Sender] = None
        self._owned, self._status, self._stop, self._warned = False, "FINISHED", None, False
        self._logged = set()  # names of the parameters that the run already has
        self._clear()

    def _clear(self):
        """Forget the values of an epoch."""
        self._train, self._valid, self._part = _Mean(None), _Mean(None), _Mean(None)
        self._count, self._prefix, self._step = 0, "", 0

    def __getstate__(self):
        # The thread belongs to one process.
        return {**self.__dict__, "_sender": None}

    @staticmethod
    def _client():
        try:
            import mlflow
        except ImportError as e:
            raise ImportError(
                'MLflowLoggerAddon needs MLflow. Install it with pip install "zae-engine[mlflow]".'
            ) from e
        return mlflow

    # Start

    def on_start(self, trainer, context):
        self._reset()
        if context.rank != 0:
            return
        mlflow = self._client()
        if self.tracking_uri is not None:
            mlflow.set_tracking_uri(str(self.tracking_uri))
        self._owned = mlflow.active_run() is None
        if self._owned:
            # MLflow would try for four minutes without a word if the address is wrong.
            limits = {"MLFLOW_HTTP_REQUEST_MAX_RETRIES": "2", "MLFLOW_HTTP_REQUEST_TIMEOUT": "15"}
            try:
                with _environment(**{name: value for name, value in limits.items() if name not in os.environ}):
                    self._open(mlflow)
            except Exception as e:
                address = urlsplit(mlflow.get_tracking_uri())
                if address.scheme in ("http", "https"):
                    e.add_note(
                        f"MLflowLoggerAddon could not start a run at {address.scheme}://{address.netloc.rpartition('@')[2]}. "
                        "Check that the server is running and that the address is right. It comes from "
                        "set_mlflow(tracking_uri=...), MLFLOW_TRACKING_URI or an earlier trainer of this program."
                    )
                raise
        try:
            self.run_id = mlflow.active_run().info.run_id
            client = mlflow.MlflowClient()
            self._describe(mlflow, trainer, client.get_run(self.run_id).data)
        except BaseException:
            if self._owned:
                mlflow.end_run("FAILED")
            raise
        self._sender = _Sender(client, self.run_id)

    def _open(self, mlflow):
        """Start a run, or continue the one of an earlier Trainer.run or a checkpoint."""
        if self.run_id is not None:
            if self._exists(mlflow):
                mlflow.start_run(run_id=self.run_id)
                return
            warnings.warn(f"MLflow does not have the run {self.run_id} that this training had. A new one starts.")
        # mlflow.set_experiment would also change the runs that other code starts later.
        experiment = None if self.experiment is None else self._experiment_id(mlflow, self.experiment)
        mlflow.start_run(experiment_id=experiment, run_name=self.run_name)

    @staticmethod
    def _experiment_id(mlflow, name: str) -> str:
        client = mlflow.MlflowClient()
        found = client.get_experiment_by_name(name)
        if found is None:
            try:
                return client.create_experiment(name)
            except mlflow.MlflowException as e:
                if e.error_code != "RESOURCE_ALREADY_EXISTS":
                    raise
                found = client.get_experiment_by_name(name)  # another program was faster
        return found.experiment_id

    def _exists(self, mlflow) -> bool:
        try:
            return mlflow.MlflowClient().get_run(self.run_id).info.lifecycle_stage == "active"
        except mlflow.MlflowException as e:
            if e.error_code == "RESOURCE_DOES_NOT_EXIST":
                return False
            raise

    def _describe(self, mlflow, trainer, data):
        """Log what describes the training. MLflow refuses to change a parameter, for example after a resume."""
        self._logged = set(data.params)
        changed = sorted(k for k, v in self.hparams.items() if data.params.get(k, str(v)[:6000]) != str(v)[:6000])
        if changed:
            warnings.warn(f"MLflow keeps the first values of {changed} in a run.")
        found = {"model": type(trainer._own_model()).__name__}
        if trainer.optimizer is not None:
            group = trainer.optimizer.param_groups[0]
            found.update(optimizer=type(trainer.optimizer).__name__, lr=float(group.get("initial_lr", group["lr"])))
        self._log_params(mlflow, {**found, **self.hparams})
        if "stop_reason" in data.tags:
            mlflow.delete_tag("stop_reason")  # of an earlier Trainer.run

    def _log_params(self, mlflow, params):
        new = {k: v for k, v in params.items() if k not in self._logged}
        if new:
            mlflow.MlflowClient().log_batch(
                self.run_id, params=[mlflow.entities.Param(k, str(v)[:6000]) for k, v in new.items()]
            )
            self._logged.update(new)

    # Values

    def _put(self, values, step):
        if values:
            self._sender.put(values, step)
        if self._sender.problem is not None and not self._warned:
            self._warned = True
            warnings.warn(f"Logging to MLflow failed: {self._sender.problem}. The training continues.")

    def _flush(self):
        """Log the mean of the batches since the last time."""
        values, self._part, self._count = self._part.values(), _Mean(None), 0
        self._put({f"{self._prefix}{name}": value for name, value in values.items()}, self._step)

    def on_epoch_start(self, trainer, context):
        self._clear()
        size = getattr(trainer.loader, "batch_size", None)
        if self._sender is not None and isinstance(size, int) and "batch_size" not in self._logged:
            self._logged.add("batch_size")
            self._sender.params = {"batch_size": size}

    def on_batch_end(self, trainer, context):
        if self._sender is None:
            return
        prefix = "" if context.mode == "train" else f"{trainer._pass_name()}_"
        if prefix != self._prefix:
            self._flush()
            self._prefix = prefix
        (self._train if context.mode == "train" else self._valid).add(context.metrics)
        self._part.add(context.metrics)
        self._step = context.consumed_batches
        self._count += 1
        if self._count >= 1 + (self._step - 1) // DENSE:
            self._flush()

    def on_epoch_commit(self, trainer, context):
        if self._sender is None:
            return
        self._flush()
        results = {f"train_{k}": v for k, v in self._train.values().items()}
        results.update({f"valid_{k}": v for k, v in self._valid.values().items()})
        # A completed epoch has no results of the test mode. The context calls those of the validation test.
        results.update({re.sub("^test_", "valid_", name): value for name, value in context.metrics.items()})
        self._put({f"epoch/{name}": value for name, value in results.items()}, context.completed_epochs)
        self._clear()

    # End

    def on_stop(self, trainer, context):
        self._stop = context.stop_reason

    def on_error(self, trainer, context, error):
        self._status = "KILLED" if isinstance(error, KeyboardInterrupt) else "FAILED"

    def cleanup(self, trainer, context):
        sender = self._sender
        if sender is None:
            return
        reached = False
        try:
            self._flush()
            if context.mode == "test" and self._status == "FINISHED":
                results = {**self._valid.values(), **_scalars(trainer.test_metrics)}
                self._put({f"epoch/test_{k}": v for k, v in results.items()}, context.completed_epochs)
            reached = sender.close()
        finally:
            self._sender = None
            # Without an answer so far, MLflow would try for minutes again.
            quick = {} if reached else {"MLFLOW_HTTP_REQUEST_MAX_RETRIES": "0", "MLFLOW_HTTP_REQUEST_TIMEOUT": "10"}
            with _environment(**quick):
                self._close(sender)

    def _close(self, sender):
        mlflow, problem = self._client(), sender.problem
        try:
            if self._stop is not None:
                sender.client.set_tag(sender.run_id, "stop_reason", self._stop)
        except Exception as e:
            problem = repr(e)
        try:
            active = mlflow.active_run()
            if self._owned and active is not None and active.info.run_id == sender.run_id:
                mlflow.end_run(self._status)
            elif self._owned:  # a step ended it, or this is not the thread that started it
                sender.client.set_terminated(sender.run_id, self._status)
        except UnicodeError:
            # Before it ends the run, MLflow prints an address with an emoji, which not every console or file can show.
            with _environment(MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT="true"):
                try:
                    sender.client.set_terminated(sender.run_id, self._status)
                except Exception as e:
                    problem = repr(e)
        except Exception as e:
            problem = repr(e)
        if sender.lost:
            warnings.warn(f"{sender.lost} values are missing in the MLflow run {sender.run_id}: {problem}")
        elif problem != sender.problem:
            warnings.warn(f"The MLflow run {sender.run_id} could not be closed: {problem}")

    def state_dict(self):
        return {} if self.run_id is None else {"run_id": self.run_id}

    def load_state_dict(self, state, version):
        self.run_id = state.get("run_id")
