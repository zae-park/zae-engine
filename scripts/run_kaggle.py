"""
Run the CUDA tests of one commit on two GPUs of Kaggle, and wait for the result.

Usage: KAGGLE_API_TOKEN=... python scripts/run_kaggle.py <commit>

The exit code is 0 if the tests passed, 1 if they failed, and 0 with a warning if Kaggle had no GPU to run them on.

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
tests = ("tests/trainer", "tests/models/builds", "tests/nn_night", "tests/loss", "tests/test_diffusion.py")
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


def no_gpu(reason: str) -> int:
    """A lack of GPUs says nothing about the commit, so it is a warning on GitHub instead of a failure."""
    print(f"::warning title=GPU tests did NOT run::{reason}")
    return 0


def main(api, commit: str) -> int:
    user = api.get_config_value("username")
    if not user:
        print("The Kaggle token was not accepted.")
        return 1
    with tempfile.TemporaryDirectory() as folder:
        write_kernel(Path(folder), user, commit)
        pushed = api.kernels_push(folder, str(RUN_LIMIT), "NvidiaTeslaT4")
    error = (pushed.error or "").lower()
    if ("gpu" in error and "quota" in error) or "session count" in error:
        return no_gpu(" ".join(pushed.error.split()))
    if pushed.error:
        print(f"Kaggle did not start the run: {pushed.error}")
        return 1
    # Without the version, Kaggle could still report the run before this one.
    kernel = f"{user}/{NAME}/{pushed.version_number}"
    status = wait(api, kernel)
    if status == "NEVER_STARTED":
        return no_gpu("Kaggle assigned no GPU. Check the phone verification, quota and open GPU sessions.")
    log = "" if status == "TIMEOUT" else fetch_log(api, kernel)
    print(log)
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
