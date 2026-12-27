"""
Run the CUDA tests of one commit on two GPUs of Kaggle, and wait for the result.

Usage: KAGGLE_API_TOKEN=... python scripts/run_kaggle.py <commit>

Needs the kaggle package and an account with a verified phone number. The commit must be on GitHub. Tests run in a
private notebook of the account and use its weekly GPU quota.
"""

import json
import sys
import tempfile
import time
from pathlib import Path

NAME = "zae-engine-gpu-check"
REPOSITORY = "https://github.com/zae-park/zae-engine.git"
RUN_LIMIT = 45 * 60  # seconds of GPU time
WAIT_LIMIT = 5 * 60 * 60  # seconds including the queue, which took more than 80 minutes before
POLL = 30

# Runs on Kaggle. A separate environment keeps the packages that Kaggle installed out of the test.
KERNEL = """
import os, subprocess, sys, tempfile

commit, repository = {commit!r}, {repository!r}
os.chdir(tempfile.mkdtemp())
os.environ.update(MPLBACKEND="Agg", OMP_NUM_THREADS="2")


def run(*command):
    print("$", *command, flush=True)
    subprocess.run(command, check=True, stderr=subprocess.STDOUT)


run("nvidia-smi")
run("git", "clone", "-q", repository, "source")
os.chdir("source")
run("git", "checkout", "-q", commit)
run(sys.executable, "-m", "pip", "install", "-q", "uv==0.14.0")
uv = (sys.executable, "-m", "uv")
run(*uv, "venv", "-q", "--python", "3.12", "../env")
python = os.path.abspath("../env/bin/python")
# Chooses the build of PyTorch that fits the driver.
run(*uv, "pip", "install", "-q", "--python", python, "--torch-backend=auto", ".", "pytest>=9.0.3,<10")
check = "import torch; print(torch.__version__, torch.cuda.device_count()); assert torch.cuda.device_count() == 2"
run(python, "-c", check)
run(python, "-m", "zae_cli.main", "doctor", "--distributed")
# Temporary measurement: how long a dead rank stays visible.
open("exit_diag.py", "w").write('''
import threading, time
from zae_engine.trainer import _distributed as d
wait = d._wait
def state(pid):
    try:
        lines = open(f"/proc/{{pid}}/status").read().splitlines()
        return [l for l in lines if l.startswith(("State", "Threads", "VmRSS"))]
    except OSError as e:
        return repr(e)
def watch(processes, launch, start):
    last = None
    while time.monotonic() - start < 40:
        now = [(p.exitcode, bool(launch.failure(r)), state(p.pid)) for r, p in enumerate(processes)]
        key = [(a, b, c[0] if isinstance(c, list) and c else c) for a, b, c in now]
        if key != last:
            print("DIAG", round(time.monotonic() - start, 3), now, flush=True)
            last = key
        time.sleep(0.02)
def patched(processes, launch, st):
    wait(processes, launch, st)
    print("DIAG wait returned", [p.exitcode for p in processes], flush=True)
    threading.Thread(target=watch, args=(list(processes), launch, time.monotonic()), daemon=True).start()
d._wait = patched
''')
subprocess.run([python, "-m", "pytest", "-p", "exit_diag", "-s", "-q", "--tb=line", "tests/trainer/addons/test_mpu.py",
                "-k", "failure_on_one_rank and exit"], stderr=subprocess.STDOUT)
tests = ("tests/trainer/addons", "tests/trainer/test_integration.py")
run(python, "-m", "pytest", *tests, "-q", "-rs", "--tb=short", "-k", "cuda or test_mpu or integration")
print("PASSED", commit)
"""


def write_kernel(folder: Path, user: str, commit: str) -> None:
    metadata = {
        "id": f"{user}/{NAME}",
        "title": NAME,
        "code_file": "check.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
    }
    (folder / "kernel-metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    (folder / "check.py").write_text(KERNEL.format(commit=commit, repository=REPOSITORY), encoding="utf-8")


def read_log(text: str) -> str:
    """Kaggle returns a JSON list of output chunks."""
    try:
        return "".join(chunk["data"] for chunk in json.loads(text))
    except (ValueError, KeyError, TypeError):
        return text


def wait(api, kernel: str, limit: float = WAIT_LIMIT, poll: float = POLL) -> str:
    """Return the final status of a run. Short failures of the service are tolerated."""
    deadline, failures, last = time.monotonic() + limit, 0, None
    while time.monotonic() < deadline:
        try:
            status, failures = api.kernels_status(kernel).status.name, 0
        except Exception as e:
            failures += 1
            if failures == 5:
                raise
            print(f"No status: {type(e).__name__}", flush=True)
        else:
            if status != last:
                print(status, flush=True)
            last = status
            if status in ("COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED"):
                return status
        time.sleep(poll)
    return "NEVER_STARTED" if last == "QUEUED" else "TIMEOUT"


def fetch_log(api, kernel: str, attempts: int = 5) -> str:
    """Return the log. A failed request must not waste a finished run."""
    for attempt in range(1, attempts + 1):
        try:
            return read_log(api.kernels_logs(kernel))
        except Exception as e:
            if attempt == attempts:
                raise
            print(f"No log: {type(e).__name__}", flush=True)
            time.sleep(30)


def main(api, commit: str) -> int:
    user = api.get_config_value("username")
    if not user:
        print("The Kaggle token was not accepted.")
        return 1
    with tempfile.TemporaryDirectory() as folder:
        write_kernel(Path(folder), user, commit)
        pushed = api.kernels_push(folder, str(RUN_LIMIT), "NvidiaTeslaT4")
    if pushed.error:
        print(f"Kaggle did not start the run: {pushed.error}")
        return 1
    # Without the version, Kaggle could still report the run before this one.
    kernel = f"{user}/{NAME}/{pushed.version_number}"
    status = wait(api, kernel)
    log = "" if status in ("TIMEOUT", "NEVER_STARTED") else fetch_log(api, kernel)
    print(log)
    if status == "NEVER_STARTED":
        print("Kaggle assigned no GPU, so no test ran. Check the phone verification, quota and open GPU sessions.")
    passed = status == "COMPLETE" and f"PASSED {commit}" in log.splitlines()
    print(f"Kaggle: {status}, tests {'passed' if passed else 'did not pass'}")
    return 0 if passed else 1


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    from kaggle.api.kaggle_api_extended import KaggleApi

    client = KaggleApi()
    client.authenticate()
    sys.exit(main(client, sys.argv[1]))
