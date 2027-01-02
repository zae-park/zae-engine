"""Read the files of recorded runs. See zae_engine/trainer/addons/watch.py for the other side."""

import json
import os
import re
from pathlib import Path
from typing import Dict, List, Optional

from filelock import FileLock, Timeout

TAIL = 65536  # bytes of the output that are read for the last lines
_ESCAPES = re.compile(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\)|[@-Z\\-_])")
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")


def watch_dir() -> Path:
    return Path(os.environ.get("ZAE_WATCH_DIR") or Path.home() / ".zae" / "watch").expanduser().absolute()


def read_json(path: Path) -> Optional[dict]:
    """The content of a small file. None if it is missing or being written."""
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def last_lines(path, count: int) -> List[str]:
    """The last lines of an output file, without anything that could control the terminal."""
    try:
        with open(path, "rb") as file:
            size = file.seek(0, os.SEEK_END)
            file.seek(max(0, size - TAIL))
            text = file.read().decode("utf-8", errors="replace")
    except OSError:
        return []
    lines = [line.rstrip("\r").rpartition("\r")[2] for line in _ESCAPES.sub("", text).split("\n")]
    lines = [_CONTROL.sub("", line.expandtabs(4)).rstrip() for line in lines]
    return [line for line in lines if line][-count:]


class Run:
    """One recorded run, or a launched program that has not started a training yet."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.start: Optional[dict] = None
        self.end: Optional[dict] = None
        self.exit: Optional[dict] = None
        self.status: Optional[dict] = None
        # {metric: {"train" or "valid": {epoch: value}}}, and {metric: {step: value}}
        self.epochs: Dict[str, Dict[str, Dict[int, float]]] = {}
        self._steps: Dict[str, Dict[int, float]] = {}
        self._unread: List[bytes] = []  # most lines are steps, which only the charts need
        self.valid_steps: Dict[str, Dict[int, float]] = {}  # the validation of each epoch, at the step of its end
        self.tests: Dict[str, float] = {}
        self.lines: List[str] = []  # results of the epochs as text
        self.completed = 0
        self.alive = True
        self._position, self._rest = 0, b""

    @property
    def name(self) -> str:
        return self.path.name

    def update(self) -> None:
        """Read what is new."""
        try:
            with open(self.path / "events.jsonl", "rb") as file:
                file.seek(self._position)
                data = file.read()
        except OSError:
            data = b""
        self._position += len(data)
        *lines, self._rest = (self._rest + data).split(b"\n")  # the last line may be incomplete
        for line in lines:
            if b'"type": "step"' in line:
                self._unread.append(line)
                continue
            try:
                event = json.loads(line)
                getattr(self, f"_on_{event['type']}", lambda event: None)(event)
            except (ValueError, KeyError, TypeError, AttributeError):
                continue  # damaged, or written by another version
        self.status = read_json(self.path / "status.json") or self.status
        self.exit = self.exit or read_json(self.path / "exit.json")

    def check_alive(self) -> None:
        """Find out whether a run without an end was killed. Its process holds a lock."""
        if self.start is None or self.end is not None:
            self.alive = self.start is None and self.exit is None
            return
        lock = FileLock(self.path / "run.lock", thread_local=False)
        try:
            lock.acquire(timeout=0)
        except Timeout:
            self.alive = True
        except (OSError, NotImplementedError):
            self.alive = True  # unknown
        else:
            lock.release()
            self.alive = False

    def _on_start(self, event):
        self.start, self.end = event, None
        self._forget(event["completed"])

    def _forget(self, completed: int):
        """A run that resumes from an earlier epoch repeats the later ones."""
        self.completed = completed
        for parts in self.epochs.values():
            for values in parts.values():
                for epoch in [e for e in values if e > completed]:
                    del values[epoch]

    @property
    def steps(self) -> Dict[str, Dict[int, float]]:
        lines, self._unread = self._unread, []
        for line in lines:
            try:
                event = json.loads(line)
                self._add_step(self._steps, event["step"], event["values"])
            except (ValueError, KeyError, TypeError, AttributeError):
                continue
        return self._steps

    @staticmethod
    def _add_step(steps, step, new):
        for name, value in new.items():
            values = steps.setdefault(name, {})
            while values and next(reversed(values)) >= step:
                values.popitem()
            values[step] = value

    def _on_epoch(self, event):
        self._forget(event["epoch"] - 1)
        self.completed = event["epoch"]
        texts = []
        for part, prefix in (("train", "train_"), ("valid", "valid_")):
            for name, value in event[part].items():
                self.epochs.setdefault(name, {}).setdefault(part, {})[event["epoch"]] = value
            texts.append(", ".join(f"{prefix}{name}: {number(value)}" for name, value in event[part].items()))
        if "step" in event:  # not in records of development versions
            self._add_step(self.valid_steps, event["step"], event["valid"])
        self.lines.append(" | ".join([f"Epoch {event['epoch']}/{event['epochs']}", *filter(None, texts)]))

    def _on_test(self, event):
        self.tests = event["values"]
        self.lines.append("Test | " + ", ".join(f"test_{k}: {number(v)}" for k, v in self.tests.items()))

    def _on_end(self, event):
        self.end = event

    @property
    def state(self) -> str:
        """starting, running, finished, stopped, failed or killed."""
        if self.start is None:
            if self.exit is None:
                return "starting"
            return "failed" if self.exit.get("code") else "finished"
        if self.end is not None:
            return self.end.get("result", "finished")
        return "running" if self.alive else "killed"

    def metrics(self) -> List[str]:
        """Names of the metrics, the loss first."""
        names = list(dict.fromkeys([*self.epochs, *self.steps]))
        return sorted(names, key=lambda name: name != "loss")

    def output(self, count: int) -> List[str]:
        """The last lines of the output. Without a file of it, the results of the epochs."""
        for path in (self.path / "output.log", (self.start or {}).get("output")):
            lines = last_lines(path, count) if path else []
            if lines:
                return lines
        return self.lines[-count:] if count else []


def number(value: float) -> str:
    """Short text for a number, with the digits of small values."""
    return f"{value:.3e}" if 0 < abs(value) < 1e-3 or abs(value) >= 1e6 else f"{value:.4f}"


def find_runs(root: Path, since: float = 0.0) -> List[Run]:
    """All runs that were written after the given time, the newest first."""
    found = []
    try:
        for path in root.iterdir():
            times = [(path / n).stat().st_mtime for n in ("events.jsonl", "launch.json") if (path / n).exists()]
            if times and max(times) >= since:
                found.append((max(times), path))
    except OSError:
        pass
    runs = [Run(path) for _, path in sorted(found, reverse=True)]
    for run in runs:
        run.update()
        run.check_alive()
    return sorted(runs, key=lambda run: not run.alive)
