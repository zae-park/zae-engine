"""The screen and the options of zae watch."""

import io
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import pytest
from click.testing import CliRunner
from filelock import FileLock
from rich.cells import cell_len
from rich.console import Console

import zae_cli
from zae_cli.main import cli
from zae_cli.modules.watch import command, records
from zae_cli.modules.watch.chart import draw
from zae_cli.modules.watch.keys import _split
from zae_cli.modules.watch.launch import launch
from zae_cli.modules.watch.records import Run, find_runs, last_lines
from zae_cli.modules.watch.screen import Screen, _following, best_of, describe, duration

SOURCE = str(Path(zae_cli.__file__).resolve().parents[1])


@pytest.fixture(autouse=True)
def root(tmp_path, monkeypatch):
    for name in ("ZAE_WATCH", "ZAE_WATCH_RUN", "TMUX"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ZAE_WATCH_DIR", str(tmp_path / "records"))
    monkeypatch.setenv("PYTHONPATH", SOURCE)
    return tmp_path / "records"


def write(path, *events, epochs=3, status=None):
    path.mkdir(parents=True, exist_ok=True)
    with open(path / "events.jsonl", "a") as file:
        for event in events:
            file.write(json.dumps({"time": 100.0, **event}) + "\n")
    default = {"time": 110.0, "mode": "train", "epoch": 2, "epochs": epochs, "batch": 1, "batches": 4, "step": 5}
    (path / "status.json").write_text(json.dumps({**default, "values": {"loss": 0.5}, **(status or {})}))
    return path


START = {"type": "start", "mode": "train", "completed": 0, "process": "a", "script": "train.py", "stoppable": True}


def epoch(number, loss, epochs=3, **others):
    return {
        "type": "epoch",
        "epoch": number,
        "epochs": epochs,
        "train": {"loss": loss, **others},
        "valid": {"loss": loss + 0.1, **others},
    }


def load(path):
    run = Run(path)
    run.update()
    run.check_alive()
    return run


def text_of(screen, width, height):
    encoding = "utf-8" if screen.unicode else "cp949"
    file = io.TextIOWrapper(io.BytesIO(), encoding=encoding, newline="\n")  # fails for other characters
    Console(width=width, height=height, file=file, legacy_windows=False).print(screen.render(width, height))
    file.flush()
    return file.buffer.getvalue().decode(encoding).removesuffix("\n")


@pytest.mark.parametrize("unicode", [True, False])
@pytest.mark.parametrize("large", [True, False])
def test_screen_fits_every_window(root, unicode, large):
    metrics = {"acc": 0.5, "a_metric_with_a_very_long_name_that_does_not_fit": 1e-9, "지표": 1234567.0}
    path = write(root / "run", START, *(epoch(i, 1 / i, **metrics) for i in range(1, 4)))
    (path / "output.log").write_text("긴 줄 " * 100 + "\n" + "x" * 500 + "\n", encoding="utf-8")
    for run in (load(path), load(write(root / "new", START)), Run(root / "missing")):
        screen = Screen(run, unicode)
        screen.large = large
        for width in (20, 40, 79, 101, 200):
            for height in (5, 10, 14, 24, 60):
                lines = text_of(screen, width, height).split("\n")
                assert len(lines) <= height and max(map(cell_len, lines)) <= width, (width, height)


def test_charts_show_both_lines_and_the_best_value(root):
    run = load(
        write(root / "run", START, epoch(1, 1.0), epoch(2, 0.5), epoch(3, 0.7), {"type": "end", "result": "finished"})
    )
    text = text_of(Screen(run), 120, 30)
    assert "train 0.7000" in text and "valid 0.8000" in text and "★ 0.6000 (epoch 2)" in text
    assert "Finished" in text and "Epoch 3/3 | train_loss: 0.7000 | valid_loss: 0.8000" in text


def test_first_epoch_shows_steps(root):
    steps = [{"type": "step", "step": i, "values": {"loss": 1 / i}} for i in range(1, 9)]
    text = text_of(Screen(load(write(root / "run", START, *steps))), 100, 30)
    assert "loss by step" in text and re.search("[\u2801-\u28ff]", text)


def test_validation_is_shown_by_steps(root):
    events = [START]
    for i in range(1, 3):
        events += [
            {"type": "step", "step": i * 10 - 5, "values": {"loss": 1.0 / i}},
            {**epoch(i, 0.6 / i), "step": i * 10},
        ]
    path = write(root / "run", *events)
    screen = Screen(load(path))
    assert screen.press("t")
    text = text_of(screen, 100, 30)
    assert "loss by step" in text and "train 0.5000" in text and "valid 0.4000" in text and "★ 0.4000 (step 20)" in text
    # A resumed run repeats the steps after its checkpoint.
    write(path, {**START, "completed": 1}, {**epoch(2, 0.2), "step": 15})
    assert load(path).valid_steps == {"loss": {10: 0.7, 15: pytest.approx(0.3)}}


@pytest.mark.parametrize(
    "result, expected", [("stopped", "Epoch 3/3"), ("failed", "Epoch 3/3"), ("finished", "Epoch 2/3")]
)
def test_ended_runs_show_the_epoch_they_were_in(root, result, expected):
    path = write(
        root / "run", START, epoch(1, 1.0), epoch(2, 0.5), {"type": "end", "result": result}, status={"epoch": 3}
    )
    progress = text_of(Screen(load(path)), 100, 30).partition("─ progress ─")[2].partition("╰")[0]
    assert expected + " " in progress


@pytest.mark.parametrize(
    "first, last, expected",
    [(1, 9, [1, 2, 4, 6, 8]), (1, 100, [1, 50, 100]), (7, 7, [7]), (980, 1040, [980, 1000, 1020, 1040])],
)
def test_places_of_the_axis_are_even(first, last, expected):
    text = draw([("blue", {first: 1.0, last: 2.0})], 50, 12)
    axis = text.plain.splitlines()[-1].split()
    assert [int(x) for x in axis] == expected


def test_chart_with_unusual_values():
    values = {1: 1.0, 2: math.nan, 3: math.inf, 4: 2.0, 5: -3.0}
    assert best_of("loss", values) == 5 and best_of("accuracy", values) == 4 and best_of("something", values) is None
    assert best_of("loss", {1: 1.0}) is None
    for line in (values, {7: 0.0}, {1: 5.0, 2: 5.0}, {1: 1e300, 2: -1e300}, {i: i % 7 for i in range(5000)}):
        lines = draw([("red", line)], 60, 12).plain.split("\n")
        assert len(lines) == 12 and max(map(len, lines)) <= 60
    assert draw([("red", {1: math.nan})], 60, 12).plain == "Waiting for values"


def test_overlapping_lines_stay_complete():
    low, high = {1: 0.0, 9: 1.0}, {1: 1.0, 9: 0.0}

    def dots(text):
        return sum(bin(ord(c) - 0x2800).count("1") for c in text.plain if 0x2800 < ord(c) <= 0x28FF)

    alone = [dots(draw([("red", line)], 60, 12)) for line in (low, high)]
    assert sum(alone) - 8 <= dots(draw([("red", low), ("blue", high)], 60, 12)) <= sum(alone)


def test_damaged_and_unfinished_lines_are_ignored(root):
    path = write(root / "run", START, epoch(1, 1.0))
    with open(path / "events.jsonl", "a") as file:
        file.write('broken\n{"type": "epoch"}\n{"type": "unknown"}\n[1]\n{"type": "end", ')
    run = load(path)
    assert run.completed == 1 and run.end is None
    with open(path / "events.jsonl", "a") as file:
        file.write('"time": 1, "result": "finished"}\n')
    run.update()
    assert run.state == "finished"


def test_output_cannot_control_the_terminal(tmp_path):
    path = tmp_path / "output.log"
    path.write_bytes(b"old\n\x1b[31mred\x1b[0m\x07 text\n\x1b]0;title\x07next\x9b2J\n 10%\r 50%\r\n\xff\xfe end\n\n")
    lines = last_lines(path, 10)
    assert lines[:2] == ["old", "red text"] and lines[3] == " 50%"
    assert not any(ord(c) < 32 or 127 <= ord(c) < 160 for line in lines for c in line)
    assert last_lines(tmp_path / "missing", 3) == []


def test_keys():
    assert _split("q\x1b[C\x1b[D\r") == ["q", "right", "left", "enter"]
    assert _split("\x1b") == ["escape"] and _split("\x1b[15~S\x1b[A") == ["s"]


def test_stop_needs_a_confirmation(root):
    path = write(root / "run", START, epoch(1, 1.0))
    with FileLock(path / "run.lock"):
        run = Run(path)
        run.update()
        screen = Screen(run)
        assert screen.press("s") and "y yes" in text_of(screen, 100, 30)
        assert screen.press("q") and not (path / "stop").exists()  # any other key only closes the question
        screen.press("s")
        screen.press("y")
        assert (path / "stop").exists()
    assert not screen.press("q")


def test_stop_is_refused_where_it_would_block_other_processes(root):
    run = Run(write(root / "run", {**START, "stoppable": False}))
    run.update()
    screen = Screen(run)
    screen.press("s")
    assert not screen.asking and "MultiGPUAddon" in screen.message


def test_next_run_of_the_same_program_is_found(root):
    first = load(write(root / "1", START))
    write(root / "2", {**START, "process": "b", "time": 200.0})
    assert _following(first) is None
    write(root / "3", {**START, "time": 200.0})
    assert _following(first).name == "3"


def test_live_runs_come_first(root):
    write(root / "old", START)
    write(root / "new", START)
    os.utime(root / "old" / "events.jsonl", (1, 1))
    assert [run.name for run in find_runs(root)] == ["new", "old"]
    code = "import sys, filelock; l = filelock.FileLock(sys.argv[1]); l.acquire(); print('ready', flush=True); input()"
    arguments = [sys.executable, "-c", code, str(root / "old" / "run.lock")]
    with subprocess.Popen(arguments, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as process:
        process.stdout.readline()
        runs = find_runs(root)
        process.communicate(b"\n")
    assert [(run.name, run.state) for run in runs] == [("old", "running"), ("new", "killed")]


@pytest.mark.parametrize("width", [60, 80, 160])
def test_list_keeps_everything_but_the_results(root, width):
    metrics = {f"metric_{i}": 0.5 for i in range(9)}
    run = load(write(root / "20270101-065506-24717", START, epoch(1, 1.0, **metrics), {"type": "end"}))
    console = Console(width=width, file=io.StringIO())
    describe([run], console)
    lines = console.file.getvalue().splitlines()
    assert len(lines) == 2 and max(map(cell_len, lines)) <= width
    assert lines[1].split()[:4] == ["20270101-065506-24717", "Finished", "train.py", "1/3"]


def test_progress_and_log_are_separate(root):
    path = write(root / "run", START, epoch(1, 1.0), epoch(2, 0.5))
    (path / "output.log").write_text("written by the program\n")
    for height in (12, 30):
        lines = text_of(Screen(load(path)), 100, height).split("\n")
        progress, log = (next(i for i, x in enumerate(lines) if f"─ {t} ─" in x) for t in ("progress", "log"))
        assert "Epoch 2/3" in lines[progress + 1] and lines[progress + 2].startswith("╰") and log == progress + 3
        assert "written by the program" in "".join(lines[log:])


def test_duration():
    assert [duration(s) for s in (5, 65, 3661, -1)] == ["0:05", "1:05", "1:01:01", "0:00"]


@pytest.mark.parametrize("code", [0, 3])
def test_program_runs_in_the_background(root, code):
    script = f"import os, sys; print(os.environ['ZAE_WATCH'], '한글'); raise SystemExit({code})"
    path = launch([sys.executable, "-c", script], root)
    for _ in range(300):
        run = load(path)
        if run.exit is not None:
            break
        time.sleep(0.1)
    assert run.exit["code"] == code and run.state == ("failed" if code else "finished")
    assert run.output(5) == ["1 한글"]


def invoke(*arguments):
    return CliRunner().invoke(cli, ["watch", *arguments], catch_exceptions=False)


def test_options(root, monkeypatch):
    assert invoke("--list").exit_code == 0
    result = invoke()
    assert result.exit_code == 0 and "zae watch python train.py" in result.output
    write(root / "run", START, epoch(1, 1.0))
    assert "run" in invoke("--list").output
    result = invoke()  # without a terminal, a summary is enough
    assert result.exit_code == 0 and "train.py" in result.output and "1/3" in result.output
    assert invoke("--run", "run").exit_code == 0
    for name in ("other", "..", ".", "../run", str(root.parent)):
        assert "There is no run" in invoke("--run", name).output
    assert "not found" in invoke("no-such-program", "--option").output
    assert invoke("--run", "run", "python").exit_code == 2
    assert "needs a terminal" in invoke("--split").output


def test_options_of_the_program_are_passed_on(root, monkeypatch):
    received = []
    monkeypatch.setattr(command, "run_here", lambda words: sys.exit(received.append(words)))
    invoke(sys.executable, "train.py", "--list", "--run", "3")
    invoke("--", sys.executable, "-x")
    assert received == [(sys.executable, "train.py", "--list", "--run", "3"), (sys.executable, "-x")]


@pytest.mark.parametrize("code", [0, 3])
def test_schedulers_get_output_and_exit_code_of_the_program(root, code):
    script = f"import os, sys; print(os.environ['ZAE_WATCH']); print('e', file=sys.stderr); raise SystemExit({code})"
    arguments = [sys.executable, "-m", "zae_cli", "watch", sys.executable, "-c", script]
    result = subprocess.run(arguments, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60)
    assert (result.returncode, result.stdout, result.stderr) == (code, "1\n", "e\n")
    assert not root.exists()


@pytest.mark.skipif(os.name == "nt", reason="Windows ends only the process that gets the signal.")
def test_schedulers_can_stop_the_program():
    arguments = [sys.executable, "-m", "zae_cli", "watch", sys.executable, "-c"]
    arguments.append("import os, time; print(os.getpid(), flush=True); time.sleep(60)")
    with subprocess.Popen(arguments, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE) as process:
        assert int(process.stdout.readline()) == process.pid
        process.terminate()
        assert process.wait(timeout=30) < 0


@pytest.mark.skipif(os.name == "nt", reason="Needs a pseudo terminal.")
def test_screen_in_a_terminal(root):
    import fcntl
    import pty
    import struct
    import termios

    write(root / "run", START, epoch(1, 1.0), epoch(2, 0.5), {"type": "end", "result": "finished"})
    process, terminal = pty.fork()
    if process == 0:
        environment = {**os.environ, "TERM": "xterm-256color", "LANG": "C.UTF-8"}
        os.execve(sys.executable, [sys.executable, "-m", "zae_cli", "watch"], environment)
    fcntl.ioctl(terminal, termios.TIOCSWINSZ, struct.pack("HHHH", 30, 100, 0, 0))
    received, closed = b"", False
    try:
        while True:
            received += os.read(terminal, 4096)
            if not closed and b"stop training" in received:
                closed = True
                os.write(terminal, b"q")
    except OSError:  # the end of the output on Linux
        pass
    finally:
        os.close(terminal)
        status = os.waitpid(process, 0)[1]
    assert status == 0 and "loss" in received.decode()
    assert received.count(b"\x1b[?1049h") == received.count(b"\x1b[?1049l") == 1  # the earlier screen returns


def test_steps_are_read_only_for_charts(root, monkeypatch):
    path = write(root / "run", START, {"type": "step", "step": 1, "values": {"loss": 1.0}}, epoch(1, 0.5))
    run = find_runs(root)[0]
    assert run._steps == {} and run.completed == 1
    assert run.steps == {"loss": {1: 1.0}}
    write(path, {"type": "step", "step": 2, "values": {"loss": 0.5}}, {"type": "step", "step": 3})
    run.update()
    assert run.steps == {"loss": {1: 1.0, 2: 0.5}}
    os.utime(path / "events.jsonl", (1000, 1000))
    assert find_runs(root, since=2000) == []


def test_missing_home_directory(monkeypatch):
    def unknown(*_):
        raise RuntimeError("Could not determine home directory.")

    monkeypatch.delenv("ZAE_WATCH_DIR")
    monkeypatch.setattr(Path, "home", unknown)
    result = invoke("--list")
    assert result.exit_code == 1 and "ZAE_WATCH_DIR" in result.output
    called = []
    monkeypatch.setattr(command, "run_here", lambda arguments: called.append(arguments) or sys.exit(0))
    assert invoke(sys.executable, "-V").exit_code == 0 and called  # schedulers get their program in any case
