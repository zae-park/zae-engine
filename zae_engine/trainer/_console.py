"""Output of a training: a live display in terminals and notebooks, and plain lines in files."""

import os
import sys
from contextlib import contextmanager
from typing import Any, Dict, Mapping

import numpy as np
import tqdm

from ._lifecycle import _scalars

# The values come before the time, because narrow windows cut off the end.
BAR_FORMAT = "{desc} {percentage:3.0f}%|{bar:10}| {n_fmt}/{total_fmt}{postfix} [{elapsed}<{remaining}, {rate_fmt}]"
LINE_INTERVAL = 30  # seconds between lines within an epoch if there is no live display


def is_live(stream) -> bool:
    """Whether the stream can replace a line that it shows. Files, pipes and CI logs cannot."""
    if "PYCHARM_HOSTED" in os.environ or "ipykernel" in sys.modules:  # they do not present themselves as terminals
        return True
    try:
        return bool(stream.isatty())
    except (AttributeError, ValueError):  # no stream, or a closed one
        return False


def _called_by_tqdm() -> bool:
    """Whether tqdm called the function that calls this one."""
    module = sys._getframe(2).f_globals.get("__name__") or ""
    return module.partition(".")[0] == "tqdm"


class _AboveBars:
    """Write lines above the progress bars, which would otherwise mix with them."""

    def __init__(self, stream):
        self._wrapped = stream
        self._pending = ""  # not written yet
        self._shown = ""  # written, but the line is not finished
        self._process = os.getpid()

    def __getattr__(self, name):
        if name == "_wrapped":  # not initialized, such as while copying
            raise AttributeError(name)
        return getattr(self._wrapped, name)

    def __eq__(self, other):
        # tqdm finds the bars of a stream by comparison.
        return self._wrapped == getattr(other, "_wrapped", other)

    def __hash__(self):
        return hash(self._wrapped)

    def _clear_bars(self) -> bool:
        """Remove the bars from the screen until the next update. Return whether there are any."""
        if os.getpid() != self._process:
            return False
        bars = [bar for bar in list(getattr(tqdm.tqdm, "_instances", ())) if not bar.disable]
        for bar in bars:
            bar.clear()
        return bool(bars)

    def fileno(self):
        # input() and debuggers ask for it before they show their prompt, which needs an empty line.
        if not _called_by_tqdm():
            self._clear_bars()
        return self._wrapped.fileno()

    def write(self, text):
        if _called_by_tqdm():  # bars move the cursor themselves
            return self._wrapped.write(text)
        self._pending += text
        lines, end, self._pending = self._pending.rpartition("\n")
        if end:
            lines, self._shown = self._shown + lines, ""
            if os.getpid() == self._process:
                tqdm.tqdm.write(lines, file=self._wrapped)
            else:
                # A forked worker of a DataLoader must not wait for the lock of the bars. Erase them instead.
                self._wrapped.write(f"\r\x1b[J{lines}\n")
        if "\r" in self._pending:  # a display of the user's own
            self.flush()
        return len(text)

    def writelines(self, lines):
        for line in lines:
            self.write(line)

    def flush(self):
        """Also show an unfinished line, such as a question to the user."""
        if self._pending:
            text, self._pending = self._pending, ""
            # Bars may have replaced the first part of the line.
            self._wrapped.write(self._shown + text if self._clear_bars() else text)
            self._shown = (self._shown + text).rpartition("\r")[2]
        self._wrapped.flush()


@contextmanager
def print_above_bars(enabled: bool):
    """Keep prints, warnings and debuggers readable while bars are shown."""
    replaced = {}
    if enabled and "ipykernel" not in sys.modules:  # notebooks separate the output themselves
        for name in ("stdout", "stderr"):
            stream = getattr(sys, name)
            if is_live(stream) and not isinstance(stream, _AboveBars):
                replaced[name] = stream, _AboveBars(stream)
                setattr(sys, name, replaced[name][1])
    try:
        yield
    finally:
        for name, (stream, wrapper) in replaced.items():
            wrapper.flush()
            if getattr(sys, name) is wrapper:
                setattr(sys, name, stream)


def postfix_of(description: Any, count: str) -> Any:
    """Order the result of print_log for a bar, which already shows the count of batches."""
    if not isinstance(description, Mapping):
        return description
    rest = {k: v for k, v in description.items() if k != "LR" and (k, v) != ("Batch", count)}
    return {**rest, **({"LR": description["LR"]} if "LR" in description else {})}


def means(log: Mapping[str, list]) -> Dict[str, float]:
    """The mean of every logged number. Other values, such as outputs, are left out."""
    result = {}
    for key, values in log.items():
        numbers = _scalars({i: v.item() if isinstance(v, np.generic) else v for i, v in enumerate(values)})
        if "output" not in key and numbers and len(numbers) == len(values):
            result[key] = float(np.mean(list(numbers.values())))
    return result


def summarize(values: Mapping[str, Any], prefix: str) -> str:
    """Return one line for the values. Small values keep their digits."""

    def show(value):
        return f"{value:.3e}" if 0 < abs(value) < 1e-3 else f"{value:.4f}"

    return ", ".join(f"{prefix}{key}: {show(value)}" for key, value in values.items())
