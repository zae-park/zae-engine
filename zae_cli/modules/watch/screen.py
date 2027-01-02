"""The screen of ``zae watch``."""

import math
import re
import time
from typing import List, Optional

from rich import box
from rich.cells import cell_len
from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.progress_bar import ProgressBar
from rich.table import Table
from rich.text import Text

from .chart import draw
from .keys import keyboard
from .records import Run, find_runs, number

TRAIN, VALID, DIM = "dodger_blue1", "dark_orange", "bright_black"
STATES = {
    "starting": ("Starting", "yellow"),
    "running": ("Running", "green"),
    "finished": ("Finished", "green"),
    "stopped": ("Stopped", "yellow"),
    "failed": ("Failed", "red"),
    "killed": ("Ended without a result", "red"),
}
_LOWER = re.compile(r"loss|err|mae|mse|perplexity|distance|(^|_)(nll|fid|wer|cer)($|_)", re.IGNORECASE)
_HIGHER = re.compile(
    r"acc|auc|auroc|iou|dice|f1|precision|recall|psnr|ssim|bleu|rouge|score|(^|_)(r2|map|sensitivity|specificity)($|_)",
    re.IGNORECASE,
)


def best_of(name: str, values) -> Optional[int]:
    """Where the best value is. None for metrics whose better direction is not known."""
    finite = {x: v for x, v in values.items() if math.isfinite(v)}
    if len(finite) < 2:
        return None
    if _LOWER.search(name):
        return min(finite, key=finite.get)
    return max(finite, key=finite.get) if _HIGHER.search(name) else None


def duration(seconds: float) -> str:
    minutes, seconds = divmod(int(max(0, seconds)), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02}:{seconds:02}" if hours else f"{minutes}:{seconds:02}"


class Screen:
    """Turn a run into something that rich can show. Keys change the attributes."""

    def __init__(self, run: Run, unicode: bool = True):
        self.run = run
        self.unicode = unicode
        self.box = box.ROUNDED if unicode else box.ASCII
        self.first, self.large, self.by_step = 0, False, False
        self.asking, self.message, self.others = False, "", 0

    def press(self, key: str) -> bool:
        """React to a key. Return False to close."""
        if self.asking:
            self.asking = False
            if key == "y":
                self._request_stop()
            return True
        self.message = ""
        if key in ("q", "escape"):
            return False
        count = max(1, len(self.run.metrics()))
        if key == "right":
            self.first = (self.first + 1) % count
        elif key == "left":
            self.first = (self.first - 1) % count
        elif key == "enter":
            self.large = not self.large
        elif key == "t":
            self.by_step = not self.by_step
        elif key == "s":
            if self.run.state != "running":
                self.message = "No training is running."
            elif not self.run.start.get("stoppable"):
                self.message = (
                    "This training uses several processes without MultiGPUAddon. Stop it where you started it."
                )
            else:
                self.asking = True
        return True

    def _request_stop(self):
        try:
            (self.run.path / "stop").touch()
            self.message = "Stop requested. The training ends after the current batch."
        except OSError as e:
            self.message = f"The stop could not be requested: {e}"

    # Parts

    def header(self) -> Table:
        run, (label, color) = self.run, STATES.get(self.run.state, (self.run.state, DIM))
        name = (run.start or {}).get("script") or run.name
        left = Text.assemble((f" {name}", "bold"), "  ", (label, f"bold {color}"))
        if run.end and run.end.get("reason"):
            left.append(f": {run.end['reason']}", color)
        if run.exit and run.exit.get("code"):
            left.append(f"  exit code {run.exit['code']}", "red")
        right = Text(style=DIM)
        if run.start:
            last = (run.end or {}).get("time") or (time.time() if run.alive else (run.status or run.start)["time"])
            elapsed = last - run.start["time"]
            right.append(duration(elapsed))
            part = self.fraction(since_start=True)
            if run.state == "running" and 0.01 < part < 1:
                right.append(f", {duration(elapsed * (1 - part) / part)} left")
        right.append(" ")
        table = Table.grid(expand=True)
        table.add_column(no_wrap=True, overflow="ellipsis", ratio=1)
        table.add_column(no_wrap=True, justify="right")
        table.add_row(left, right)
        return table

    def fraction(self, since_start: bool = False) -> float:
        """The completed part of the run, or of what it has to do since it started or resumed."""
        status, run = self.run.status, self.run
        if run.state == "finished":
            return 1.0
        if not status or not status["batches"]:
            return 0.0
        part = status["batch"] / status["batches"]
        if run.start["mode"] == "test":
            return part
        done = status["epoch"] - 1 + (part if status["mode"] == "train" else 1.0)
        first = run.start["completed"] if since_start else 0
        done = max(done, run.completed)
        return min(1.0, max(0.0, (done - first) / max(1, status["epochs"] - first)))

    def chart(self, name: str, width: int, height: int) -> Panel:
        run = self.run
        parts = run.epochs.get(name, {})
        train, valid = parts.get("train", {}), parts.get("valid", {})
        steps, valid_steps = run.steps.get(name, {}), run.valid_steps.get(name, {})
        # One epoch is no line yet, but its steps are.
        by_step = bool(steps) and (self.by_step or max(len(train), len(valid)) < 2)
        if by_step:
            train, valid = steps, valid_steps
        series = [(c, s) for c, s in ((TRAIN, train), (VALID, valid)) if s]
        legend = Text(no_wrap=True, overflow="ellipsis")
        line = "━━" if self.unicode else "--"
        recent = "recent batches" if by_step and not valid else "train"
        for label, color, values in ((recent, TRAIN, train), ("valid", VALID, valid)):
            if values:
                legend.append(f"{line} {label} ", color)
                legend.append(f"{number(next(reversed(values.values())))}  ", f"bold {color}")
        best = best_of(name, series[-1][1]) if series and (valid or not by_step) else None
        if best is not None:
            legend.append(f"{'★' if self.unicode else '@'} {number(series[-1][1][best])}", "yellow")
            where = f" ({'step' if by_step else 'epoch'} {best})"
            if cell_len(legend.plain + where) <= width - 4:
                legend.append(where, DIM)
        picture = draw(series, width - 4, height - 3, best, braille=self.unicode)
        title = Text.assemble((name, "bold"), (f" by {'step' if by_step else 'epoch'}", DIM))
        return Panel(Group(legend, picture), title=title, box=self.box, border_style=DIM, width=width, height=height)

    def panel(self, title: str, content, width: int, height: int) -> Panel:
        title = Text(title, "bold")
        return Panel(
            content, title=title, title_align="left", box=self.box, border_style=DIM, width=width, height=height
        )

    def charts(self, width: int, height: int) -> Table:
        names = self.run.metrics() or ["loss"]
        names = names[self.first % len(names) :] + names[: self.first % len(names)]
        columns = 1 if self.large else max(1, min(len(names), width // 50))
        rows = 1 if self.large else max(1, min(math.ceil(len(names) / columns), height // 14))
        table = Table.grid()
        for r in range(rows):
            shown = names[r * columns : (r + 1) * columns]
            sizes = [width // columns + (i < width % columns) for i in range(columns)]
            table.add_row(*(self.chart(n, w, height // rows) for n, w in zip(shown, sizes)))
        return table

    def progress(self, width: int) -> Table:
        status = self.run.status or {}
        table = Table.grid(padding=(0, 1))
        if not status:
            table.add_row(Text("Waiting for Trainer.run" if self.run.alive else "No training was recorded", DIM))
            return table
        testing = self.run.start["mode"] == "test"
        # After a run, the status still has its last batch. That may be of an epoch before the last completed one.
        epoch = self.run.completed if self.run.state == "finished" else max(status["epoch"], self.run.completed)
        epoch = max(epoch, 1)
        label = "Test" if testing else f"Epoch {min(epoch, status['epochs'])}/{status['epochs']}"
        mode = "test" if testing else {"test": "valid"}.get(status["mode"], status["mode"])
        position = Text(f"{mode} {status['batch']}/{status['batches']}  ")
        if self.run.state == "finished":
            position, status = Text(), {"values": self.run.tests}
        for name, value in status["values"].items():
            position.append(f"{name}={number(value)} ", DIM)
        position.no_wrap, position.overflow = True, "ellipsis"
        bar = ProgressBar(1.0, self.fraction(), width=max(10, min(40, width // 4)))
        room = width - 4 - bar.width - cell_len(label) - 3
        position.truncate(max(1, room), overflow="ellipsis")
        table.add_row(label, bar, position)
        return table

    def output(self, count: int, width: int) -> Text:
        text = Text(no_wrap=True, overflow="ellipsis")
        for i, line in enumerate(self.run.output(count)):
            line = Text(line)
            line.highlight_regex(r"\btrain_[^\s|]+: [^\s,|]+", TRAIN)
            line.highlight_regex(r"\b(?:valid|test)_[^\s|]+: [^\s,|]+", VALID)
            line.truncate(width, overflow="ellipsis")
            text.append_text(line if i == 0 else Text("\n").append_text(line))
        return text

    def footer(self) -> Text:
        if self.asking:
            text = Text(" Stop the training after the current batch?  y yes   n no", "bold yellow")
        elif self.message:
            text = Text(f" {self.message}", "yellow")
        else:
            arrows = "←/→" if self.unicode else "left/right"
            axis = "epochs" if self.by_step else "steps"
            keys = [("q", "close"), (arrows, "metric"), ("Enter", "enlarge"), ("t", axis), ("s", "stop training")]
            text = Text(" ")
            for key, meaning in keys:
                text.append(key, "bold").append(f" {meaning}   ", DIM)
            if self.others:
                text.append(f"{self.others} more running: zae watch --list", DIM)
        text.no_wrap, text.overflow = True, "ellipsis"
        return text

    def render(self, width: int, height: int) -> Group:
        """Everything in the given size. Small windows lose the charts first."""
        rest = height - 2  # header and footer
        lines = 3 if self.large else max(3, rest // 4 - 1)
        charts = rest - lines - 5  # the progress and the log have borders
        parts: List = [self.header()]
        if charts >= 8:
            parts.append(self.charts(width, charts))
        else:
            lines = rest - 5
        if lines >= 1:
            # The progress changes in place, while the log is what the program has written.
            parts.append(self.panel("progress", self.progress(width), width, 3))
            parts.append(self.panel("log", self.output(lines, width - 4), width, lines + 2))
        elif rest >= 3:
            parts.append(self.panel("progress", self.progress(width), width, rest))
        parts.append(self.footer())
        return Group(*parts)


def _following(run: Run) -> Optional[Run]:
    """A newer run of the same program, such as the next fold of a cross validation."""
    for other in find_runs(run.path.parent, since=run.start["time"] - 60):  # clocks of network drives differ
        if (
            other.path != run.path
            and other.start
            and other.start.get("process") == run.start.get("process")
            and other.start["time"] > run.start["time"]
        ):
            return other
    return None


def show(run: Run, follow: bool, console: Console, others: int = 0) -> Run:
    """Show a run until the user closes the screen. Return the run that was shown last."""
    try:
        "★⣿─".encode(console.encoding)
        unicode = True
    except (UnicodeEncodeError, LookupError):
        unicode = False
    screen = Screen(run, unicode)
    screen.others = others
    drawn = checked = searched = -math.inf
    size = None
    with keyboard() as read, Live(console=console, screen=True, auto_refresh=False) as live:
        try:
            while True:
                keys = read(0.1)
                if not all(screen.press(key) for key in keys):
                    break
                now = time.monotonic()
                if not keys and console.size == size and now - drawn < 0.5:
                    continue
                screen.run.update()
                if now - checked >= 2:
                    checked = now
                    screen.run.check_alive()
                if follow and screen.run.end and screen.run.exit is None and now - searched >= 2:
                    searched = now
                    screen.run = _following(screen.run) or screen.run
                drawn, size = now, console.size
                live.update(screen.render(size.width, size.height), refresh=True)
        except (KeyboardInterrupt, EOFError):
            pass
    return screen.run


def describe(runs: List[Run], console: Console) -> None:
    """List runs."""
    rows = []
    for run in runs:
        label, color = STATES.get(run.state, (run.state, DIM))
        epochs = (run.status or {}).get("epochs", 0)
        script = Text((run.start or {}).get("script", ""))
        last = Text(run.lines[-1].partition(" | ")[2] if run.lines else "")
        rows.append(
            (Text(run.name), Text(label, color), script, Text(f"{run.completed}/{epochs}" if epochs else ""), last)
        )
    titles = ("Run", "State", "Script", "Epoch", "Last results")
    widths = [max([cell_len(title), *(row[i].cell_len for row in rows)]) for i, title in enumerate(titles)]
    room = max(cell_len(titles[-1]), console.width - sum(widths[:-1]) - len(titles) - 1)
    table = Table(box=None, header_style="bold", pad_edge=False)
    for title, width in zip(titles, widths):
        table.add_column(title, no_wrap=True, min_width=min(width, room) if title == titles[-1] else width)
    for row in rows:
        row[-1].truncate(room, overflow="ellipsis")  # only the results may be cut off
        table.add_row(*row)
    console.print(table)
