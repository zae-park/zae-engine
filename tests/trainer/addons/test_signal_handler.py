import os
import signal
import subprocess
import sys
import textwrap
import threading
from pathlib import Path

import pytest
import torch

from zae_engine.trainer import Trainer
from zae_engine.trainer.addons import AddOnSpec, LifecycleAddon, SignalHandlerAddon, StateManagerAddon

BATCH = {"x": torch.ones(2, 1)}
SIGNALS = (signal.SIGINT, signal.SIGTERM)


class Task(Trainer):
    """Runs an action while the batch with the given number is processed."""

    action_at, action = None, None

    def train_step(self, batch):
        if self.progress_checker.consumed_batches == self.action_at:
            self.action()
        return {"loss": self.model(batch["x"]).square().mean()}

    test_step = train_step


def make(*addons, action_at=None, action=None, **kwargs):
    model = torch.nn.Linear(1, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    trainer = Task.add_on(*addons)(model, torch.device("cpu"), "train", optimizer, log_bar=False, **kwargs)
    trainer.action_at, trainer.action = action_at, action
    return trainer


@pytest.fixture(autouse=True)
def original_handlers():
    before = [signal.getsignal(s) for s in SIGNALS]
    yield
    after = [signal.getsignal(s) for s in SIGNALS]
    for signum, handler in zip(SIGNALS, before):
        signal.signal(signum, handler)
    assert after == before


@pytest.mark.parametrize("signum", SIGNALS)
def test_first_signal_stops_before_the_next_batch(signum):
    trainer = make(SignalHandlerAddon, action_at=2, action=lambda: signal.raise_signal(signum))
    trainer.run(3, [BATCH, BATCH])
    p = trainer.progress_checker
    assert (p.completed_epochs, p.consumed_batches) == (1, 3)
    assert trainer.stop_reason == f"received {signum.name}"
    # A later run starts clean and can be stopped again.
    trainer.run(1, [BATCH])
    assert trainer.stop_reason is None and p.completed_epochs == 2


def test_second_signal_interrupts_and_still_cleans_up():
    events = []

    class Observer(LifecycleAddon):
        addon_spec = AddOnSpec("observer")

        def on_error(self, trainer, context, error):
            events.append((type(error), context.stop_reason))

        def cleanup(self, trainer, context):
            events.append("cleanup")

    def twice():
        signal.raise_signal(signal.SIGINT)
        signal.raise_signal(signal.SIGINT)

    trainer = make(SignalHandlerAddon, Observer, action_at=0, action=twice)
    with pytest.raises(KeyboardInterrupt):
        trainer.run(1, [BATCH])
    assert events == [(KeyboardInterrupt, "received SIGINT"), "cleanup"]


def test_handlers_are_restored_after_an_error():
    def fail():
        assert signal.getsignal(signal.SIGINT) is not signal.default_int_handler
        raise RuntimeError("step")

    with pytest.raises(RuntimeError, match="step"):
        make(SignalHandlerAddon, action_at=0, action=fail).run(1, [BATCH])


def test_ignored_and_foreign_handlers_are_respected():
    signal.signal(signal.SIGTERM, signal.SIG_IGN)

    def foreign(signum, frame):
        pass

    def replace():
        assert signal.getsignal(signal.SIGTERM) is signal.SIG_IGN
        signal.signal(signal.SIGINT, foreign)

    try:
        make(SignalHandlerAddon, action_at=0, action=replace).run(1, [BATCH])
        assert signal.getsignal(signal.SIGINT) is foreign
    finally:
        signal.signal(signal.SIGINT, signal.default_int_handler)
        signal.signal(signal.SIGTERM, signal.SIG_DFL)


def test_only_selected_signals_are_handled():
    def check():
        assert signal.getsignal(signal.SIGTERM) is signal.SIG_DFL

    make(SignalHandlerAddon, action_at=0, action=check, signals=["SIGINT"]).run(1, [BATCH])
    with pytest.raises(ValueError, match="SIGNOPE"):
        make(SignalHandlerAddon, signals=["SIGNOPE"])
    with pytest.raises(TypeError):
        make(SignalHandlerAddon, signals="SIGINT")


def test_failed_registration_restores_everything(monkeypatch):
    original = signal.signal

    def fail(signum, handler):
        if signum == signal.SIGTERM and callable(handler):
            raise ValueError("unsupported")
        return original(signum, handler)

    monkeypatch.setattr(signal, "signal", fail)
    with pytest.raises(ValueError, match="unsupported"):
        make(SignalHandlerAddon).run(1, [BATCH])


def test_other_threads_train_without_handlers():
    trainer, caught = make(SignalHandlerAddon), []

    def run():
        with pytest.warns(UserWarning, match="main thread"):
            trainer.run(1, [BATCH])
        caught.append(True)

    thread = threading.Thread(target=run)
    thread.start()
    thread.join()
    assert caught and trainer.progress_checker.completed_epochs == 1


def test_distributed_runs_are_rejected(monkeypatch):
    from zae_engine.trainer import _lifecycle

    monkeypatch.setattr(_lifecycle.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(_lifecycle.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(_lifecycle.dist, "get_world_size", lambda: 2)
    with pytest.raises(RuntimeError, match="distributed"):
        make(SignalHandlerAddon).run(1, [BATCH])


def test_checkpoint_written_with_or_without_the_handler_can_be_loaded(tmp_path):
    make(StateManagerAddon, save_path=str(tmp_path)).save_checkpoint()
    trainer = make(SignalHandlerAddon, StateManagerAddon, save_path=str(tmp_path))
    trainer.load_checkpoint()
    trainer.save_checkpoint()
    make(StateManagerAddon, save_path=str(tmp_path)).load_checkpoint()


# Loader workers


class DyingLoader:
    """Loader whose workers ended with the signal, like spawned workers after Ctrl+C."""

    batch_size, num_workers = 2, 1
    error = RuntimeError("DataLoader worker (pid(s) 1) exited unexpectedly")

    def __init__(self, trainer, during_fetch):
        self.trainer, self.during_fetch = trainer, during_fetch

    def __len__(self):
        return 3

    def __iter__(self):
        yield BATCH
        if self.during_fetch:
            self.trainer.request_stop("fetch")
        raise self.error


# The socket of a worker disappears shortly before the worker itself.
@pytest.mark.parametrize("error", [DyingLoader.error, FileNotFoundError(2, "No such file"), EOFError()])
@pytest.mark.parametrize("during_fetch", [True, False])
def test_dead_workers_after_a_stop_are_not_an_error(monkeypatch, during_fetch, error):
    monkeypatch.setattr(DyingLoader, "error", error)
    trainer = make(LifecycleAddon)
    trainer.action_at, trainer.action = (None if during_fetch else 0), lambda: trainer.request_stop("step")
    trainer.run(2, DyingLoader(trainer, during_fetch))
    assert trainer.stop_reason and trainer.progress_checker.completed_epochs == 0


def test_other_loader_errors_are_raised():
    trainer = make(LifecycleAddon)
    loader = DyingLoader(trainer, True)
    sent = "Caught {} in DataLoader worker process 0."
    for error in (ValueError("bad"), RuntimeError(sent.format("RuntimeError")), OSError(sent.format("OSError"))):
        loader.error = error
        with pytest.raises(type(error)):
            trainer.run(1, loader)
    loader = DyingLoader(trainer, False)
    with pytest.raises(RuntimeError, match="exited unexpectedly"):
        trainer.run(1, loader)


SCRIPT = """
import os, signal, sys, time, torch
from torch.utils.data import DataLoader, TensorDataset
from zae_engine.trainer import Trainer
from zae_engine.trainer.addons import SignalHandlerAddon, StateManagerAddon

class Task(Trainer):
    def train_step(self, batch):
        if self.progress_checker.consumed_batches == 9:
            print("READY", flush=True)
            if os.name == "nt":
                # Ctrl+C reaches every process of this console, including the loader workers.
                os.kill(0, signal.CTRL_C_EVENT)
        time.sleep(0.05 if self.progress_checker.consumed_batches >= 9 else 0)
        return {"loss": self.model(batch[0]).square().mean()}
    test_step = train_step

if __name__ == "__main__":
    path, context = sys.argv[1:]
    if os.name == "nt":
        import ctypes

        # The parent may have passed on the setting to ignore Ctrl+C.
        assert ctypes.windll.kernel32.SetConsoleCtrlHandler(None, False)
    model = torch.nn.Linear(1, 1)
    loader = DataLoader(TensorDataset(torch.ones(200, 1)), batch_size=25, num_workers=2, multiprocessing_context=context)
    trainer = Task.add_on(SignalHandlerAddon, StateManagerAddon)(
        model, torch.device("cpu"), "train", torch.optim.SGD(model.parameters(), lr=0.1), log_bar=False,
        save_path=path, checkpoint_every=1,
    )
    trainer.run(1000, loader)
    print("STOPPED", trainer.stop_reason, trainer.progress_checker.completed_epochs, flush=True)
    trainer.load_checkpoint()
    print("RESUMABLE", trainer.progress_checker.completed_epochs, flush=True)
"""


REAL_SIGNALS = [("fork", "SIGINT"), ("spawn", "SIGINT"), ("fork", "SIGTERM")]


@pytest.mark.parametrize("context, signum", [("spawn", "SIGINT")] if os.name == "nt" else REAL_SIGNALS)
def test_real_signal_with_loader_workers(tmp_path, context, signum):
    import zae_engine

    script = tmp_path / "train.py"
    script.write_text(textwrap.dedent(SCRIPT))
    # The child needs a process group or console of its own, so that the tests do not get the signal.
    isolated = {"creationflags": subprocess.CREATE_NEW_CONSOLE} if os.name == "nt" else {"start_new_session": True}
    process = subprocess.Popen(
        [sys.executable, str(script), str(tmp_path / "saves"), context],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env={**os.environ, "PYTHONPATH": str(Path(zae_engine.__file__).parents[1])},
        **isolated,
    )

    def kill():
        process.kill() if os.name == "nt" else os.killpg(process.pid, signal.SIGKILL)

    killer = threading.Timer(120, kill)
    killer.start()
    try:
        output = ""
        for line in process.stdout:
            output += line
            if line.startswith("READY") and os.name != "nt":
                if signum == "SIGINT":  # a terminal sends Ctrl+C to all processes, kill sends SIGTERM to one
                    os.killpg(process.pid, signal.SIGINT)
                else:
                    process.send_signal(signal.SIGTERM)
        assert process.wait() == 0, output
    finally:
        killer.cancel()
        if process.poll() is None:
            kill()
            process.wait()
    assert f"STOPPED received {signum} 1" in output, output
    assert "RESUMABLE 1" in output, output


LOCK_SCRIPT = """
import multiprocessing.synchronize as sync, os, signal, sys, time, torch
from multiprocessing import current_process
from torch.utils.data import DataLoader, Dataset, get_worker_info
from zae_engine.trainer import Trainer
from zae_engine.trainer.addons import MultiGPUAddon, SignalHandlerAddon

# The second worker of each loader is still importing when the signal arrives.
if sys.argv[3:] == ["slow"] and current_process().name.endswith(":2" if sys.argv[2] == "distributed" else "-2"):
    time.sleep(3)

class Data(Dataset):
    def __len__(self):
        return 64

    def __getitem__(self, i):
        if i == 9 and get_worker_info():
            enter = sync.Condition.__enter__

            def interrupted(self):
                sync.Condition.__enter__ = enter
                result = enter(self)
                os.killpg(0, signal.SIGINT)
                return result

            sync.Condition.__enter__ = interrupted
        return torch.ones(1)

def own_init(worker_id):
    # One call, so that lines of two workers do not mix.
    os.write(1, f"IGNORED {signal.getsignal(signal.SIGINT) is signal.SIG_IGN}\\n".encode())

class Task(Trainer):
    def train_step(self, batch):
        return {"loss": self.model(batch).square().mean()}
    test_step = train_step

if __name__ == "__main__":
    signal.signal(signal.SIGINT, signal.default_int_handler)
    model = torch.nn.Linear(1, 1)
    distributed = sys.argv[2] == "distributed"
    addons = (SignalHandlerAddon, MultiGPUAddon) if distributed else (SignalHandlerAddon,)
    cpu = torch.device("cpu")
    trainer = Task.add_on(*addons)(
        model,
        [cpu, cpu] if distributed else cpu,
        "train",
        torch.optim.SGD(model.parameters(), lr=0.1),
        log_bar=False,
    )
    loader = DataLoader(
        Data(), batch_size=4, num_workers=2, multiprocessing_context=sys.argv[1], worker_init_fn=own_init
    )
    trainer.run(1000, loader)
    print("STOPPED", trainer.stop_reason, loader.worker_init_fn is own_init, flush=True)
"""


@pytest.mark.skipif(os.name == "nt", reason="needs process groups")
@pytest.mark.parametrize(
    "context, strategy, start",
    [
        ("fork", "single", "fast"),
        ("spawn", "single", "fast"),
        ("forkserver", "single", "fast"),
        ("spawn", "distributed", "fast"),
        ("spawn", "single", "slow"),
        ("spawn", "distributed", "slow"),
    ],
)
def test_signal_while_a_worker_holds_a_shared_lock(tmp_path, context, strategy, start):
    """
    The main process waited without end for a lock of a worker that Ctrl+C had ended.

    A worker that Ctrl+C ended while it started raised an error in the main process.
    """
    import zae_engine

    script = tmp_path / "train.py"
    script.write_text(LOCK_SCRIPT)
    with open(tmp_path / "output", "w+") as output:
        process = subprocess.Popen(
            [sys.executable, str(script), context, strategy, start],
            stdout=output,
            stderr=subprocess.STDOUT,
            env={**os.environ, "PYTHONPATH": str(Path(zae_engine.__file__).parents[1])},
            start_new_session=True,
        )
        try:
            code = process.wait(60)
        except subprocess.TimeoutExpired:
            code = "timeout"
        finally:
            try:
                os.killpg(process.pid, signal.SIGKILL)  # also workers that were left behind
            except ProcessLookupError:
                pass
            process.wait()
        output.seek(0)
        text = output.read()
    assert code == 0 and "STOPPED received SIGINT True" in text, (code, text)
    assert "Traceback" not in text, text
    assert "IGNORED True" in text and "IGNORED False" not in text, text


@pytest.mark.parametrize("position", [0, 1])
def test_signal_while_handlers_are_restored(monkeypatch, position):
    addon = SignalHandlerAddon()
    before = [signal.getsignal(s) for s in SIGNALS]
    addon.install(lambda reason: None)
    signal.raise_signal(signal.SIGINT)
    original, calls = signal.signal, []

    def interrupted(signum, handler):
        calls.append(signum)
        if len(calls) == position + 1:
            signal.raise_signal(signal.SIGINT)
        return original(signum, handler)

    monkeypatch.setattr(signal, "signal", interrupted)
    # SIGINT is restored first. Afterwards the original handler raises directly.
    with pytest.raises(KeyboardInterrupt):
        addon._restore()
    monkeypatch.undo()
    addon._restore()
    assert [signal.getsignal(s) for s in SIGNALS] == before
