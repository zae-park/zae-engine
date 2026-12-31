import subprocess
import sys
import threading

import pytest
from click.testing import CliRunner

from zae_cli.main import cli
from zae_cli.modules import doctor


@pytest.mark.parametrize("arguments", [["doctor"], ["doctor", "--verbose"]])
@pytest.mark.parametrize("driver", [False, True])
def test_doctor_reports_the_system(monkeypatch, arguments, driver):
    def run(command, **_):
        if not driver:
            raise FileNotFoundError
        return subprocess.CompletedProcess(command, 0, "memory.total" if len(command) > 1 else "| NVIDIA-SMI |", "")

    monkeypatch.setattr(doctor.subprocess, "run", run)
    result = CliRunner().invoke(cli, arguments, catch_exceptions=False)
    assert result.exit_code == 0
    for text in ("Running zae doctor...", "Operating System:", "CPU:", "PyTorch is installed.", "check complete"):
        assert text in result.output
    assert ("NVIDIA-SMI" in result.output) == driver
    assert ("NVIDIA SMI: Not found" in result.output) != driver
    assert ("memory.total" in result.output) == (driver and len(arguments) > 1)
    assert "\r" not in result.output  # no spinner in files


def test_doctor_without_torch_or_setuptools(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch.utils.cpp_extension", None)
    monkeypatch.setenv("CUDA_HOME", "/somewhere")
    assert "PyTorch is installed" in doctor.check_torch_info() and "/somewhere" in doctor.check_torch_info()
    monkeypatch.setitem(sys.modules, "torch", None)
    assert doctor.check_torch_info() == "[✗] PyTorch is not installed."


@pytest.mark.parametrize("fails", [False, True])
def test_spinner_ends_with_the_check(monkeypatch, capsys, fails):
    monkeypatch.setattr(doctor.sys.stdout, "isatty", lambda: True, raising=False)

    def check():
        assert threading.active_count() > before
        if fails:
            raise OSError("failed check")
        return "done"

    before = threading.active_count()
    if fails:
        with pytest.raises(OSError, match="failed check"):
            doctor._with_spinner(check)
    else:
        assert doctor._with_spinner(check) == "done"
    assert threading.active_count() == before
    assert "\r-" in capsys.readouterr().out


@pytest.mark.parametrize("build, message", [(None, "only supports the CPU"), ("13.0", "needs CUDA 13.0")])
def test_unused_gpu_is_explained(monkeypatch, build, message):
    import torch

    monkeypatch.setattr(torch.version, "cuda", build)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert message in doctor.check_gpu_use("NVIDIA SMI:\n| Tesla T4 |")
    assert doctor.check_gpu_use("[✗] NVIDIA SMI: Not found.") is None
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert doctor.check_gpu_use("NVIDIA SMI:\n| Tesla T4 |") is None


def test_failing_driver_is_no_success(monkeypatch):
    failed = subprocess.CompletedProcess(["nvidia-smi"], 9, "Couldn't communicate with the driver.", "")
    monkeypatch.setattr(doctor.subprocess, "run", lambda *_, **__: failed)
    result = doctor.check_nvidia_smi()
    assert result.startswith("[✗]") and "communicate" in result
