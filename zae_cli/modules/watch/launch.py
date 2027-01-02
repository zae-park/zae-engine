"""Start a program in the background, independent of the terminal. Runs as a script in the process that waits for it."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path


def launch(command, root: Path) -> Path:
    """Start the command, and return the directory of its record."""
    name = time.strftime("%Y%m%d-%H%M%S-") + str(os.getpid())
    path, count = root / name, 1
    while True:
        try:
            path.mkdir(mode=0o700, parents=True)
            break
        except FileExistsError:
            count += 1
            path = root / f"{name}-{count}"
    (path / "launch.json").write_text(json.dumps({"time": time.time()}), encoding="utf-8")
    environment = {
        **os.environ,
        "ZAE_WATCH": "1",
        "ZAE_WATCH_RUN": str(path),
        "PYTHONUNBUFFERED": "1",  # show prints immediately
        "PYTHONIOENCODING": os.environ.get("PYTHONIOENCODING", "utf-8"),
    }
    if os.name == "nt":
        # A hidden console of its own, so that neither Ctrl+C nor closing the window reaches it.
        options = {"creationflags": subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP}
    else:
        options = {"start_new_session": True}
    subprocess.Popen(
        [sys.executable, os.path.abspath(__file__), str(path), *command],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env=environment,
        **options,
    )
    return path


def run_here(command) -> None:
    """
    Replace this process by the command, and record its trainings.

    Schedulers such as Airflow and CI have no terminal. They need the output and the exit code of the program itself,
    and have to be able to stop it.
    """
    environment = {**os.environ, "ZAE_WATCH": "1", "PYTHONUNBUFFERED": "1"}
    environment.pop("ZAE_WATCH_RUN", None)
    sys.stdout.flush()
    if os.name != "nt":
        os.execvpe(command[0], command, environment)
    sys.exit(subprocess.run(command, env=environment).returncode)  # Windows cannot replace a process


def supervise(path: Path, command) -> None:
    """Run the command, and record how it ended."""
    with open(path / "output.log", "ab") as output:
        try:
            code = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT).returncode
        except OSError as e:
            output.write(f"{e}\n".encode())
            code = 127
    temporary = path / "exit.tmp"
    temporary.write_text(json.dumps({"time": time.time(), "code": code}), encoding="utf-8")
    os.replace(temporary, path / "exit.json")


if __name__ == "__main__":
    supervise(Path(sys.argv[1]), sys.argv[2:])
