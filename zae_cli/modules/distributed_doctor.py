"""Report whether training with several processes works on this computer."""

import os
import signal
import subprocess
import sys
import tempfile
from typing import List, Optional, Tuple

import click
import torch
import torch.distributed as dist

ISSUES = "https://github.com/zae-park/zae-engine/issues"
TIMEOUT = 120  # seconds for one check
CHECKS = {
    "broadcast": "PyTorch: copy a tensor to all processes",
    "all_reduce": "PyTorch: sum a tensor over processes",
    "ddp": "PyTorch: average gradients with DDP",
    "training": "zae-engine: train with MultiGPUAddon",
}


def find_setups() -> List[Tuple[str, str, List[str]]]:
    """Return the description, backend and devices of every setup that this computer can check."""
    setups = [("CPU, two processes", "gloo", ["cpu", "cpu"])]
    count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if count > 1:
        backend = "nccl" if dist.is_nccl_available() else "gloo"
        setups.append(("Two GPUs", backend, ["cuda:0", "cuda:1"]))
    elif count == 1:
        setups.append(("One GPU shared by two processes", "gloo", ["cuda:0", "cuda:0"]))
    return setups


def run_command(command: List[str], timeout: float, **options) -> int:
    """Return the exit code. After the timeout, end the command with every process that it started."""
    process = subprocess.Popen(command, start_new_session=os.name != "nt", **options)
    try:
        return process.wait(timeout)
    except BaseException:
        if os.name == "nt":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(process.pid)], capture_output=True)
        else:
            os.killpg(process.pid, signal.SIGKILL)
        process.wait()
        raise


def run_check(name: str, backend: str, devices: List[str]) -> Optional[str]:
    """Run one check in a new Python process. Return None, or the last line of its error."""
    command = [sys.executable, "-m", "zae_cli.modules.distributed_checks", name, backend, *devices]
    # A file instead of a pipe, which a remaining process would keep open.
    with tempfile.TemporaryFile() as output:
        try:
            options = {
                "stdout": output,
                "stderr": subprocess.STDOUT,
                "env": {**os.environ, "PYTHONIOENCODING": "utf-8"},
            }
            code = run_command(command, TIMEOUT, **options)
        except subprocess.TimeoutExpired:
            return f"No result after {TIMEOUT} seconds"
        if code == 0:
            return None
        output.seek(0)
        lines = output.read().decode(errors="replace").strip().splitlines()
    return lines[-1].strip() if lines else f"Exit code {code}"


def conclude(torch_failed: bool, engine_failed: bool) -> str:
    if torch_failed and engine_failed:
        return "PyTorch itself fails here, so MultiGPUAddon cannot work. Check the PyTorch installation and driver."
    if torch_failed:
        return "MultiGPUAddon works. PyTorch itself fails in the checks above, so avoid them in your own code."
    if engine_failed:
        return f"PyTorch works, but MultiGPUAddon does not. Please report this output at {ISSUES}"
    return "Works."


def run_distributed_doctor() -> bool:
    """Print the result of every check and return whether MultiGPUAddon works in every setup."""
    print(f"PyTorch {torch.__version__}, Python {sys.version.split()[0]}, {sys.platform}")
    if not dist.is_available():
        print("FAILED This build of PyTorch has no distributed training.")
        return False
    works = True
    setups = find_setups()
    for description, backend, devices in setups:
        print(f"\n{description} ({backend})")
        failed = set()
        for name, text in CHECKS.items():
            if sys.stdout.isatty():  # a check takes several seconds
                click.echo(f"  ...    {text}\r", nl=False)
            error = run_check(name, backend, devices)
            result = click.style("OK    ", fg="green") if error is None else click.style("FAILED", fg="red")
            click.echo(f"  {result} {text}")
            if error is not None:
                failed.add(name)
                print(f"         {error}")
        print(f"  => {conclude(bool(failed - {'training'}), 'training' in failed)}")
        works = works and "training" not in failed
    if len(setups) == 1:
        print("\nNo CUDA device was found, so only the CPU was checked.")
    elif setups[1][2][0] == setups[1][2][1]:
        print("\nOnly one GPU was found. Communication between GPUs was not checked.")
    return works
