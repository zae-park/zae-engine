import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

path = Path(__file__).parents[1] / "scripts" / "run_kaggle.py"
spec = importlib.util.spec_from_file_location("run_kaggle", path)
script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(script)


class FakeKaggle:
    def __init__(self, statuses, output, error=None):
        self.statuses, self.output, self.error, self.asked = list(statuses), output, error, set()

    def get_config_value(self, name):
        return "someone"

    def kernels_push(self, folder, timeout, accelerator):
        self.metadata = json.loads((Path(folder) / "kernel-metadata.json").read_text())
        self.code = (Path(folder) / self.metadata["code_file"]).read_text()
        self.accelerator = accelerator
        return SimpleNamespace(error=self.error, version_number=7)

    def kernels_status(self, kernel):
        self.asked.add(kernel)
        status = self.statuses.pop(0)
        if isinstance(status, Exception):
            raise status
        return SimpleNamespace(status=SimpleNamespace(name=status))

    def kernels_logs(self, kernel):
        self.asked.add(kernel)
        return json.dumps([{"stream_name": "stdout", "data": part} for part in self.output])


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch):
    monkeypatch.setattr(script.time, "sleep", lambda seconds: None)


def test_success_needs_the_marker_of_this_commit():
    api = FakeKaggle(["QUEUED", OSError(), "RUNNING", "COMPLETE"], ["3 passed\nPASSED", " abc\n"])
    assert script.main(api, "abc") == 0
    assert api.asked == {"someone/zae-engine-gpu-check/7"} and api.accelerator == "NvidiaTeslaT4"
    assert api.metadata["is_private"] is True
    compile(api.code, "check.py", "exec")
    assert "'abc'" in api.code


@pytest.mark.parametrize(
    "statuses, output", [(["ERROR"], ["PASSED abc\n"]), (["COMPLETE"], ["PASSED old\n"]), (["COMPLETE"], [""])]
)
def test_other_results_fail(statuses, output):
    assert script.main(FakeKaggle(statuses, output), "abc") == 1


def test_log_download_is_repeated():
    api = FakeKaggle(["COMPLETE"], ["PASSED abc\n"])
    download, failures = api.kernels_logs, [OSError(), OSError()]

    def flaky(kernel):
        if failures:
            raise failures.pop()
        return download(kernel)

    api.kernels_logs = flaky
    assert script.main(api, "abc") == 0


@pytest.mark.parametrize("statuses, result", [(["QUEUED"], "NEVER_STARTED"), (["QUEUED", "RUNNING"], "TIMEOUT")])
def test_timeout_tells_whether_the_run_started(monkeypatch, statuses, result):
    clock = iter(range(100))
    monkeypatch.setattr(script.time, "monotonic", lambda: next(clock))
    assert script.wait(FakeKaggle(statuses, []), "kernel", limit=len(statuses) + 1) == result


def test_missing_gpu_is_a_warning_and_not_a_failure(monkeypatch, capsys):
    for error in ("Weekly GPU quota exceeded", "Maximum batch GPU session count of 2 reached."):
        assert script.main(FakeKaggle([], [], error=error), "abc") == 0
        assert error in capsys.readouterr().out
    monkeypatch.setattr(script, "wait", lambda api, kernel: "NEVER_STARTED")
    assert script.main(FakeKaggle([], []), "abc") == 0
    output = capsys.readouterr().out
    assert output.startswith("::warning title=GPU tests did NOT run::") and "passed" not in output


def test_refused_and_unreachable_runs_fail(monkeypatch):
    for error in ("Invalid slug", "Dataset storage quota exceeded"):
        assert script.main(FakeKaggle([], [], error=error), "abc") == 1
    with pytest.raises(OSError):
        script.main(FakeKaggle([OSError()] * 5, []), "abc")
    monkeypatch.setattr(script, "wait", lambda api, kernel: "TIMEOUT")
    assert script.main(FakeKaggle([], []), "abc") == 1
