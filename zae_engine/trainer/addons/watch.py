import json
import os
import socket
import stat
import sys
import time
import uuid
import warnings
from pathlib import Path
from typing import Optional, Union

from filelock import FileLock, Timeout

from .._lifecycle import AddOnSpec, HookResult, _scalars
from .core import LifecycleAddon

_PROCESS = uuid.uuid4().hex  # the runs of one program belong together
STATUS_INTERVAL = 0.5  # seconds between updates of status.json, and between looks for a stop request


def _watch_dir() -> Path:
    """The directory of all runs. zae_cli/modules/watch.py uses the same."""
    return Path(os.environ.get("ZAE_WATCH_DIR") or Path.home() / ".zae" / "watch").expanduser().absolute()


def watch_requested() -> bool:
    """Whether the user wants to watch trainers without WatchAddon."""
    return os.environ.get("ZAE_WATCH", "0") not in ("", "0")


def _output_file() -> Optional[str]:
    """The file that receives the output, such as nohup.out. None for terminals and where it cannot be found."""
    try:
        number = sys.stderr.fileno()
        if stat.S_ISREG(os.fstat(number).st_mode):
            path = os.readlink(f"/proc/self/fd/{number}")
            return path if os.path.isfile(path) else None
    except (AttributeError, OSError, ValueError):
        pass
    return None


class _Mean:
    """Means of scalars without keeping them. Like the line of an epoch, without names that contain ``skip``."""

    def __init__(self, skip: Optional[str] = "output"):
        self.sums, self.counts, self.skip = {}, {}, skip

    def add(self, values):
        for name, value in values.items():
            if self.skip is None or self.skip not in name:
                self.sums[name] = self.sums.get(name, 0.0) + value
                self.counts[name] = self.counts.get(name, 0) + 1

    def values(self):
        return {name: total / self.counts[name] for name, total in self.sums.items()}


class WatchAddon(LifecycleAddon):
    """
    Add-on that records a training for the command ``zae watch``.

    The command shows charts, the progress and the output in any terminal of the same computer, also for a training in
    the background. Closing it does not affect the training.

    Parameters
    ----------
    watch_dir : str or Path, optional
        Directory of the recorded runs. Default is the environment variable ZAE_WATCH_DIR, or ``~/.zae/watch``.

    Attributes
    ----------
    watch_path : Path or None
        Directory of the latest run. None before the first one.

    Notes
    -----
    - ``zae watch python train.py`` and the environment variable ``ZAE_WATCH=1`` record every Trainer without this add-on.
    - Charts show the mean of every logged number per epoch, and the results of metric_on_epoch_end. With MultiGPUAddon,
      the means are those of the first process.
    - Runs of the same Trainer, and runs resumed with StateManagerAddon, continue the same record.
    - A problem with the files issues a warning and ends the record, but never the training.
    - Records are small text files. They are not deleted automatically.

    Examples
    --------
    >>> import json, tempfile
    >>> import torch
    >>> from zae_engine.trainer import Trainer
    >>> from zae_engine.trainer.addons import WatchAddon
    >>> class Task(Trainer):
    ...     def train_step(self, batch):
    ...         return {"loss": self.model(batch).square().mean()}
    ...
    ...     def test_step(self, batch):
    ...         return self.train_step(batch)
    ...
    >>> model = torch.nn.Linear(2, 1)
    >>> optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    >>> trainer = Task.add_on(WatchAddon)(model, "cpu", "train", optimizer, watch_dir=tempfile.mkdtemp())
    >>> trainer.run(n_epoch=2, loader=[torch.ones(4, 2)] * 3)  # meanwhile, run "zae watch" in another terminal
    """

    addon_spec = AddOnSpec("zae.watch")

    def __init__(self, *, watch_dir: Optional[Union[str, os.PathLike]] = None):
        self.watch_dir = None if watch_dir is None else Path(watch_dir).expanduser().absolute()
        self.watch_path: Optional[Path] = None
        self._lock = None
        self._reset()

    def _reset(self):
        self._active, self._stoppable, self._error = False, False, None
        self._train, self._valid, self._recent = _Mean(), _Mean(), _Mean()
        self._started = self._last_status = self._last_step = 0.0
        self._length = 0  # batches of the latest training pass

    def __getstate__(self):
        # The lock belongs to one process.
        return {**self.__dict__, "_lock": None, "_active": False}

    # Files

    def _open(self, path: Path) -> bool:
        """Take a directory for this run, unless another one uses it."""
        path.mkdir(mode=0o700, parents=True, exist_ok=True)
        lock = FileLock(path / "run.lock", thread_local=False)
        try:
            lock.acquire(timeout=1)  # zae watch takes it for a moment to find out whether the run is alive
        except Timeout:
            return False
        self._lock, self.watch_path = lock, path
        return True

    def _choose(self):
        if self.watch_path is not None and self.watch_path.is_dir() and self._open(self.watch_path):
            return  # the same trainer, or a resumed one
        launched = os.environ.get("ZAE_WATCH_RUN") if self.watch_dir is None else None
        name = time.strftime("%Y%m%d-%H%M%S-") + str(os.getpid())
        base = Path(launched) if launched else (self.watch_dir or _watch_dir()) / name
        count = 1
        while True:
            path = base if count == 1 else base.with_name(f"{base.name}-{count}")
            if not (path / "events.jsonl").exists() and self._open(path):
                return
            count += 1

    def _event(self, kind, **values):
        line = json.dumps({"type": kind, "time": time.time(), **values}) + "\n"
        with open(self.watch_path / "events.jsonl", "a", encoding="utf-8", newline="\n") as file:
            file.write(line)

    def _status(self, trainer, context, started=True):
        state = trainer._run_state
        running = self._train if context.mode == "train" else self._valid
        status = {
            "time": time.time(),
            "mode": context.mode,
            "epoch": context.completed_epochs + 1,
            "epochs": state.epochs,
            # Before the first batch, state still has the position in the validation of the epoch before.
            "batch": state.batch if started else 0,
            "batches": state.batches if started else self._length,
            "step": context.consumed_batches,
            "values": running.values(),
        }
        temporary = self.watch_path / "status.tmp"
        temporary.write_text(json.dumps(status), encoding="utf-8")
        try:
            os.replace(temporary, self.watch_path / "status.json")
        except PermissionError:  # Windows cannot replace a file while it is read. The next update will.
            pass

    def _guarded(self, action, *args, **kwargs):
        """Recording must never end a training."""
        if not self._active:
            return None
        try:
            return action(*args, **kwargs)
        except Exception as e:  # such as a full disk, or no home directory
            self._active = False
            warnings.warn(f"The record for zae watch ended: {e!r}. The training continues.")
            return None

    # Hooks

    def on_start(self, trainer, context):
        self._reset()
        # Only one process records. A stop must reach all others as well.
        self._active = context.rank == 0
        self._stoppable = context.world_size == 1 or trainer._distributed is not None
        self._guarded(self._begin, context)

    def _begin(self, context):
        self._choose()
        (self.watch_path / "stop").unlink(missing_ok=True)
        self._started = self._last_step = time.monotonic()
        self._event(
            "start",
            mode=context.mode,
            completed=context.completed_epochs,
            process=os.environ.get("ZAE_WATCH_RUN") or _PROCESS,
            host=socket.gethostname(),
            script=os.path.basename(sys.argv[0]) if sys.argv else "",
            output=_output_file(),
            stoppable=self._stoppable,
        )

    def on_epoch_start(self, trainer, context):
        self._train, self._valid = _Mean(), _Mean()
        self._guarded(self._status, trainer, context, started=False)

    def on_batch_end(self, trainer, context):
        if not self._active:
            return None
        (self._train if context.mode == "train" else self._valid).add(context.metrics)
        if context.mode == "train":
            self._length = trainer._run_state.batches
            self._recent.add(context.metrics)
        return self._guarded(self._progress, trainer, context)

    def _progress(self, trainer, context):
        now = time.monotonic()
        # Long runs get fewer points per second, so that the file stays small.
        if self._recent.sums and now - self._last_step >= max(1.0, (now - self._started) / 500):
            self._last_step = now
            self._event("step", step=context.consumed_batches, values=self._recent.values())
            self._recent = _Mean()
        if now - self._last_status < STATUS_INTERVAL:
            return None
        self._last_status = now
        self._status(trainer, context)
        if self._stoppable and (self.watch_path / "stop").exists():
            (self.watch_path / "stop").unlink(missing_ok=True)
            return HookResult(stop="requested in zae watch")
        return None

    def _results(self, context):
        results = {"train": self._train.values(), "valid": self._valid.values()}
        for name, value in context.metrics.items():
            for prefix, part in (("train_", "train"), ("test_", "valid")):
                if name.startswith(prefix):
                    results[part][name[len(prefix) :]] = value
        return results

    def on_epoch_commit(self, trainer, context):
        state = trainer._run_state
        self._guarded(
            self._event,
            "epoch",
            epoch=context.completed_epochs,
            epochs=state.epochs,
            step=context.consumed_batches,
            **self._results(context),
        )

    def on_error(self, trainer, context, error):
        self._error = type(error).__name__

    def cleanup(self, trainer, context):
        self._guarded(self._finish, trainer, context)
        self._active = False
        lock, self._lock = self._lock, None
        if lock is not None:
            lock.release()

    def _finish(self, trainer, context):
        if context.mode == "test" and self._valid.sums and not self._train.sums:
            values = {**self._valid.values(), **_scalars(trainer.test_metrics)}
            self._event("test", values=values)
        if self._error is not None:
            self._event("end", result="failed", reason=self._error)
        elif context.stop_reason is not None:
            self._event("end", result="stopped", reason=context.stop_reason)
        else:
            self._event("end", result="finished")

    def state_dict(self):
        return {} if self.watch_path is None else {"path": str(self.watch_path)}

    def load_state_dict(self, state, version):
        self.watch_path = Path(state["path"]) if state.get("path") else None
