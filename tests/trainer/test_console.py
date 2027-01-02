"""What a training shows in terminals and in files."""

import io
import os
import re
import sys
import time
import warnings

import numpy as np
import pytest
import torch
import tqdm

from zae_engine.trainer import Trainer, _console


class Terminal(io.StringIO):
    encoding = "utf-8"

    def isatty(self):
        return True


class Task(Trainer):
    act = staticmethod(lambda step: None)

    def train_step(self, batch):
        self.act(self.progress_checker.get_step())
        loss = self.model(batch).square().mean()
        return {"loss": loss, "small": loss.detach() * 0 + 2e-5, "output": np.zeros(3), "name": "a", "many": np.ones(4)}

    test_step = train_step


@pytest.fixture(autouse=True)
def no_ide(monkeypatch):
    monkeypatch.delenv("PYCHARM_HOSTED", raising=False)
    monkeypatch.delitem(sys.modules, "ipykernel", raising=False)


def build(mode="train", act=None, **options):
    model = torch.nn.Linear(2, 1, bias=False)
    torch.nn.init.ones_(model.weight)
    cls = type("ActingTask", (Task,), {"act": staticmethod(act)}) if act else Task
    # Names and arrays have no mean, which the display of a batch would need.
    cls = type("Shown", (cls,), {"print_log": lambda self, cur_batch, num_batch: self.shown(cur_batch, num_batch)})
    cls.shown = lambda self, i, n: {"Batch": f"{i}/{n}", "LR": "0", "loss": "4.0"}
    return cls(model, "cpu", mode, torch.optim.SGD(model.parameters(), lr=0.0), **options)


BATCHES = [torch.ones(4, 2)] * 3


@pytest.mark.parametrize("log_bar", [True, False])
def test_results_of_every_epoch_stay(capsys, log_bar):
    build(log_bar=log_bar).run(2, BATCHES, BATCHES)
    captured = capsys.readouterr()
    values = "{0}_loss: 4.0000, {0}_small: 2.000e-05"
    line = f"| {values.format('train')} | {values.format('valid')}\n"
    assert captured.err == f"Epoch 1/2 {line}Epoch 2/2 {line}"  # neither bars nor control characters in files
    assert captured.out.count("Batch") == (0 if log_bar else 12)


def test_mode_test_shows_its_results(capsys):
    build("test").run(1, BATCHES)
    assert capsys.readouterr().err == "Test | test_loss: 4.0000, test_small: 2.000e-05\n"


def test_own_metrics_replace_means_and_hooks_get_the_same_values(capsys):
    trainer = build()
    trainer.metric_on_epoch_end = lambda: {"loss": 0.5}
    trainer.run(1, BATCHES)
    assert capsys.readouterr().err == "Epoch 1/1 | train_loss: 0.5000, train_small: 2.000e-05\n"
    assert trainer.train_metrics == {"loss": 0.5}


def test_long_epochs_report_to_files(capsys, monkeypatch):
    monkeypatch.setattr("zae_engine.trainer._trainer.LINE_INTERVAL", 0)
    trainer = build()
    trainer.run(1, BATCHES, BATCHES)
    text = capsys.readouterr().err
    assert "Epoch 1/1 train 2/3 | loss: 4.0, LR: 0\n" in text
    assert "Epoch 1/1 valid 2/3 | loss: 4.0, LR: 0\n" in text and "test" not in text
    trainer.toggle("test")
    trainer.run(1, BATCHES)
    text = capsys.readouterr().err
    assert "Test test 2/3 | " in text and "valid" not in text


def counting(**options):
    """A trainer whose n-th batch logs the number n."""
    trainer = build(**options)
    numbers = iter(range(1, 100))
    trainer.train_step = lambda batch: {
        "loss": trainer.model(batch).mean(),
        "n": float(next(numbers)),
        "output": [1, 2],
    }
    return trainer


@pytest.mark.parametrize("log_bar", [True, False])
def test_means_of_the_last_batches(capsys, monkeypatch, log_bar):
    monkeypatch.setattr("zae_engine.trainer._trainer.LINE_INTERVAL", 0)
    trainer = counting(log_every=2, log_bar=log_bar)
    trainer.run(2, [torch.ones(4, 2)] * 5, BATCHES)
    captured = capsys.readouterr()
    lines = [line for line in captured.err.splitlines() if "valid " not in line]
    assert [line for line in lines if "_loss" not in line] == [
        "Epoch 1/2 train 2/5 | loss: 2.0000, n: 1.5000, LR: 0.000e+00",
        "Epoch 1/2 train 4/5 | loss: 2.0000, n: 3.5000, LR: 0.000e+00",
        # The fifth batch is in the line of its epoch, and not mixed with the next one.
        "Epoch 2/2 train 2/5 | loss: 2.0000, n: 6.5000, LR: 0.000e+00",
        "Epoch 2/2 train 4/5 | loss: 2.0000, n: 8.5000, LR: 0.000e+00",
    ]
    assert lines[2].startswith("Epoch 1/2 | train_loss: 2.0000, train_n: 3.0000 | valid_loss")
    assert captured.out.count("Batch") == (0 if log_bar else 6)  # only validation


def test_means_of_the_last_batches_in_test_mode_and_without_numbers(capsys):
    trainer = build("test", log_every=2)
    trainer.run(1, BATCHES)
    assert capsys.readouterr().err.startswith("Test test 2/3 | loss: 4.0000, small: 2.000e-05\nTest | ")
    trainer = build(log_every=5)  # longer than the epoch
    trainer.run(1, BATCHES)
    assert capsys.readouterr().err.count("\n") == 1


def test_means_of_the_last_batches_stay_above_the_bar(monkeypatch):
    terminal = Terminal()
    monkeypatch.setattr(sys, "stdout", terminal)
    monkeypatch.setattr(sys, "stderr", terminal)
    monkeypatch.setattr(tqdm.std, "_screen_shape_wrapper", lambda: lambda stream: (90, 24))
    build(act=lambda step: time.sleep(0.12), log_every=2).run(1, [torch.ones(4, 2)] * 4)
    text = terminal.getvalue()
    assert "3/4, loss=4.0, LR=0 [" in text  # the bar is still there
    values = "loss: 4.0000, small: 2.000e-05, LR: 0.000e+00"
    assert screen(text) == [
        f"Epoch 1/1 train 2/4 | {values}",
        f"Epoch 1/1 train 4/4 | {values}",
        "Epoch 1/1 | train_loss: 4.0000, train_small: 2.000e-05",
    ]


@pytest.mark.parametrize("value", [-1, 1.5, True, "10"])
def test_invalid_log_every(value):
    with pytest.raises(ValueError, match="log_every"):
        build(log_every=value)


def test_log_every_of_the_user_keeps_its_meaning(capsys):
    from zae_engine.trainer.addons import LifecycleAddon

    class Own(LifecycleAddon):
        def __init__(self, *, log_every=7):
            self.log_every = log_every

    trainer = build()
    trainer.log_every = 1
    trainer.run(1, BATCHES)
    assert trainer.log_every == 1 and capsys.readouterr().err.count("\n") == 1

    model = torch.nn.Linear(2, 1)
    trainer = Task.add_on(Own)(model, "cpu", "train", torch.optim.SGD(model.parameters(), lr=0.1), log_every=3)
    assert dict(trainer._lifecycle_addons).popitem()[1].log_every == 3 and trainer._log_every == 0


def test_validation_keeps_its_names_outside_the_display():
    trainer = build()
    trainer.metric_on_epoch_end = lambda: {"own": 1.0}
    trainer.run(1, BATCHES, BATCHES)
    assert trainer.test_metrics == {"own": 1.0} and len(trainer.log_test["loss"]) == 3


def screen(text):
    """The lines that a terminal shows after the text."""
    lines, row, column = [""], 0, 0
    for part in re.findall(r"\x1b\[[A-Z]|[\r\n]|[^\x1b\r\n]+", text):
        if part == "\x1b[A":
            row -= 1
        elif part == "\x1b[J":
            lines[row:] = [lines[row][:column]]
        elif part == "\r":
            column = 0
        elif part == "\n":  # terminals also return to the first column
            row, column = row + 1, 0
            lines += [""] * (row + 1 - len(lines))
        else:
            lines[row] = lines[row][:column].ljust(column) + part + lines[row][column + len(part) :]
            column += len(part)
    return [line.rstrip() for line in lines if line.strip()]


def test_output_during_training_stays_above_the_bars(monkeypatch):
    terminal = Terminal()
    monkeypatch.setattr(sys, "stdout", terminal)
    monkeypatch.setattr(sys, "stderr", terminal)
    # The width, which tqdm needs to erase whole lines. It cannot ask this terminal for it.
    monkeypatch.setattr(tqdm.std, "_screen_shape_wrapper", lambda: lambda stream: (90, 24))

    def act(step):
        time.sleep(0.12)  # bars change at most every 0.1 seconds
        if step == 2:
            print("one", 1, end=" ")
            print("line")
            print("dots", end="", flush=True)
            print("...")
            for _ in tqdm.tqdm(range(2), desc="own bar"):
                pass

    build(act=act).run(1, BATCHES)
    assert sys.stdout is terminal and sys.stderr is terminal
    text = terminal.getvalue()
    assert "2/3, loss=4.0, LR=0 [" in text and "Batch" not in text
    lines = screen(text)
    assert lines[:2] == ["one 1 line", "dots..."] and lines[2].startswith("own bar: 100%")
    assert lines[3:] == ["Epoch 1/1 | train_loss: 4.0000, train_small: 2.000e-05"]


def test_streams_return_after_an_error_and_warnings_are_recorded(monkeypatch):
    terminal = Terminal()
    monkeypatch.setattr(sys, "stderr", terminal)

    def act(step):
        warnings.warn("odd")
        print("unfinished", end="", file=sys.stderr)
        raise ValueError("stop")

    with pytest.warns(UserWarning, match="odd"), pytest.raises(ValueError, match="stop"):
        build(act=act).run(1, BATCHES)
    assert sys.stderr is terminal and "unfinished" in terminal.getvalue()


@pytest.mark.skipif(os.name == "nt", reason="Needs a pseudo terminal.")
def test_input_works_during_training(tmp_path):
    import pty

    script = tmp_path / "script.py"
    script.write_text(
        "import torch\n"
        "from zae_engine.trainer import Trainer\n"
        "class Task(Trainer):\n"
        "    def train_step(self, batch):\n"
        "        print('answer', input('Continue? '))\n"
        "        return {'loss': self.model(batch).mean()}\n"
        "    test_step = train_step\n"
        "model = torch.nn.Linear(2, 1)\n"
        "Task(model, 'cpu', 'train', torch.optim.SGD(model.parameters(), 0.1)).run(1, [torch.ones(1, 2)])\n"
    )
    environment = {**os.environ, "PYTHONPATH": os.pathsep.join(os.path.abspath(p) for p in sys.path if p)}
    process, terminal = pty.fork()
    if process == 0:
        os.execve(sys.executable, [sys.executable, str(script)], environment)
    received = b""
    try:
        while True:
            received += os.read(terminal, 4096)
            if received.endswith(b"Continue? "):
                os.write(terminal, b"yes\n")
    except OSError:  # the end of the output on Linux
        pass
    finally:
        os.close(terminal)
        status = os.waitpid(process, 0)[1]
    lines = screen(received.decode())
    assert (
        status == 0 and lines[:2] == ["Continue? yes", "answer yes"] and lines[2].startswith("Epoch 1/1 | train_loss")
    )


def test_streams_without_a_terminal(monkeypatch):
    closed = io.StringIO()
    closed.close()
    assert not any(map(_console.is_live, (None, closed, io.StringIO())))
    assert _console.is_live(Terminal())
    monkeypatch.setenv("PYCHARM_HOSTED", "1")
    assert _console.is_live(io.StringIO())
