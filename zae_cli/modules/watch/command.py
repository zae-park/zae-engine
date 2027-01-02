"""What ``zae watch`` does with its options."""

import os
import shlex
import shutil
import subprocess
import sys

import click
from rich.console import Console

from .launch import launch, run_here
from .records import Run, find_runs, watch_dir
from .screen import describe, show


def run_watch(name, listing, split, command) -> None:
    terminal = sys.stdin.isatty() and sys.stdout.isatty()
    try:
        root = watch_dir()
    except RuntimeError as e:
        if not command or terminal:
            raise click.ClickException(f"{e} Set ZAE_WATCH_DIR to a directory for the records.")
        root = None  # the command itself does not need it
    console = Console()
    if listing:
        runs = find_runs(root)
        if runs:
            describe(runs[:30], console)
        else:
            click.echo(f"No recorded runs in {root}")
        return
    if command and name:
        raise click.UsageError("Use either --run or a command.")
    if split and not (sys.stdin.isatty() and sys.stdout.isatty()):
        raise click.ClickException("--split needs a terminal.")
    if split and os.name == "nt":
        raise click.ClickException("--split needs tmux, which Windows does not have. Use a second window instead.")
    if split and shutil.which("tmux") is None:
        raise click.ClickException("--split needs tmux. Install it, or use a second terminal instead.")

    if command:
        if shutil.which(command[0]) is None:
            raise click.ClickException(f"{command[0]} was not found.")
        if not terminal:
            run_here(command)
        path = launch(command, root)
        click.echo(f"Started in the background as {path.name}")
    elif name:
        path = root / name
        if path.parent != root or name == ".." or not path.is_dir():
            raise click.ClickException(f"There is no run {name}. See zae watch --list")
    else:
        runs = find_runs(root)
        if not runs:
            click.echo(f"No recorded runs in {root}")
            click.echo("Start a training with: zae watch python train.py")
            click.echo("For a training that you start yourself, set ZAE_WATCH=1 or add WatchAddon to the Trainer.")
            return
        path = runs[0].path

    if split:
        _split(path)
        return
    run = Run(path)
    if terminal:
        others = [] if command or name else [r for r in runs[1:] if r.alive]
        run = show(run, follow=bool(command) or not name, console=console, others=len(others))
    run.update()
    run.check_alive()
    describe([run], console)
    if run.alive:
        click.echo(f"The training continues. Show it again with: zae watch --run {path.name}")
    if (path / "output.log").exists():
        click.echo(f"Output: {path / 'output.log'}")


def _split(path) -> None:
    """Show the run in the upper part of a tmux window, and keep a shell in the lower part."""
    view = shlex.join(
        ["env", f"ZAE_WATCH_DIR={path.parent}", sys.executable, "-m", "zae_cli", "watch", "--run", path.name]
    )
    lines = shutil.get_terminal_size().lines
    shell = max(5, lines // 4)
    if os.environ.get("TMUX"):
        subprocess.run(
            ["tmux", "split-window", "-d", "-v", "-b", "-l", str(max(5, lines - shell - 1)), view], check=True
        )
    else:
        os.execvp("tmux", ["tmux", "new-session", view, ";", "split-window", "-v", "-l", str(shell)])
