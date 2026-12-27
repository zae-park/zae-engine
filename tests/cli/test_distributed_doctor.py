import subprocess
import sys
import time

import pytest
import torch
from click.testing import CliRunner

from zae_cli.main import cli
from zae_cli.modules import distributed_doctor as doctor


@pytest.mark.parametrize("name", doctor.CHECKS)
def test_checks_pass_on_cpu(name):
    assert doctor.run_check(name, "gloo", ["cpu", "cpu"]) is None


def test_failed_and_stuck_checks_are_described(monkeypatch):
    assert "KeyError" in doctor.run_check("missing", "gloo", ["cpu", "cpu"])

    def stuck(command, timeout, **kwargs):
        raise subprocess.TimeoutExpired(command, timeout)

    monkeypatch.setattr(doctor, "run_command", stuck)
    assert "No result" in doctor.run_check("ddp", "gloo", ["cpu", "cpu"])


def test_stuck_command_ends_with_its_children(tmp_path):
    beat = tmp_path / "beat"
    child = f"import time\nwhile True:\n    open({str(beat)!r}, 'a').write('x')\n    time.sleep(0.05)"
    parent = f"import subprocess, sys\nsubprocess.run([sys.executable, '-c', {child!r}])"
    with pytest.raises(subprocess.TimeoutExpired):
        doctor.run_command([sys.executable, "-c", parent], 5)
    size = beat.stat().st_size
    time.sleep(1)
    assert beat.stat().st_size == size > 0


@pytest.mark.parametrize(
    "gpus, nccl, expected",
    [
        (0, True, None),
        (1, True, ("gloo", ["cuda:0", "cuda:0"])),
        (2, True, ("nccl", ["cuda:0", "cuda:1"])),
        (3, False, ("gloo", ["cuda:0", "cuda:1"])),
    ],
)
def test_setups_follow_the_hardware(monkeypatch, gpus, nccl, expected):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: gpus > 0)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: gpus)
    monkeypatch.setattr(torch.distributed, "is_nccl_available", lambda: nccl)
    setups = [setup[1:] for setup in doctor.find_setups()]
    assert setups == [("gloo", ["cpu", "cpu"])] + ([expected] if expected else [])


@pytest.mark.parametrize(
    "failed, code, message",
    [
        ((), 0, "=> Works."),
        (("all_reduce", "ddp"), 0, "avoid them in your own code"),
        (("ddp", "training"), 1, "PyTorch itself fails here"),
        (("training",), 1, doctor.ISSUES),
    ],
)
def test_command_names_the_culprit(monkeypatch, failed, code, message):
    monkeypatch.setattr(doctor, "find_setups", lambda: [("Test", "gloo", ["cpu", "cpu"])])
    monkeypatch.setattr(doctor, "run_check", lambda name, *_: "exit code 3221225477" if name in failed else None)
    result = CliRunner().invoke(cli, ["doctor", "--distributed"])
    assert result.exit_code == code and message in result.output
    assert result.output.count("exit code 3221225477") == len(failed)
