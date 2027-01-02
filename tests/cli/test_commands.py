"""Run every command as users do, in a process of its own."""

import os
import re
import runpy
import ssl
import subprocess
import sys

import click
import numpy as np
import pytest
from click.testing import CliRunner

from zae_cli.main import cli

RUN = "from zae_cli.main import cli; cli(prog_name='zae')"


@pytest.mark.parametrize("encoding", ["utf-8", "cp949"])
@pytest.mark.parametrize("command", sorted(cli.commands))
def test_every_command_works(command, encoding, tmp_path):
    # A pipe on Korean Windows has the encoding cp949, which has no check mark.
    path = os.pathsep.join(os.path.abspath(p) for p in sys.path if p)
    environment = {**os.environ, "PYTHONIOENCODING": encoding, "PYTHONUTF8": "0", "PYTHONPATH": path}
    environment["ZAE_WATCH_DIR"] = str(tmp_path / "records")
    result = subprocess.run(
        [sys.executable, "-c", RUN, command], cwd=tmp_path, env=environment, capture_output=True, timeout=120
    )
    assert result.returncode == 0, result.stderr.decode(encoding, "replace")
    assert result.stdout and b"Traceback" not in result.stderr
    if command == "doctor":
        assert ("[✓] PyTorch" if encoding == "utf-8" else "[OK] PyTorch") in result.stdout.decode(encoding)
    if command == "tree":
        text = result.stdout.decode(encoding)
        assert "?" not in text and re.search(r"Trainer\r?\n(\W+)\w", text)


def test_example_asks_before_it_replaces_a_file(tmp_path, monkeypatch):
    path = tmp_path / "mine.py"
    path.write_text("my work")
    CliRunner().invoke(cli, ["example", "--path", str(path)], input="n\n", catch_exceptions=False)
    assert "my work" not in path.read_text()  # nobody can answer without a terminal, so scripts work as before

    path.write_text("my work")
    monkeypatch.setattr("sys.stdin.isatty", lambda: True, raising=False)
    monkeypatch.setattr("sys.stdout.isatty", lambda: True, raising=False)
    monkeypatch.setattr("click.confirm", lambda *_, abort: (_ for _ in ()).throw(click.Abort()))
    with pytest.raises(click.Abort):
        cli(["example", "--path", str(path)], standalone_mode=False)
    assert path.read_text() == "my work"


def test_generated_example_runs(tmp_path, monkeypatch, capsys):
    pd = pytest.importorskip("pandas")
    monkeypatch.chdir(tmp_path)
    cli(["example"], standalone_mode=False)

    def digits(name, **_):
        labels = np.arange(200) % 10
        images = np.zeros((200, 784))
        images[np.arange(200), labels * 70] = 255
        result = type("Bunch", (), {})()
        result.data, result.target = pd.DataFrame(images), pd.Series(labels.astype(str), dtype="category")
        return result

    monkeypatch.setattr("sklearn.datasets.fetch_openml", digits)
    context = ssl._create_default_https_context
    runpy.run_path("zae_example.py", run_name="__main__")
    assert "Elapsed time" in capsys.readouterr().out
    assert ssl._create_default_https_context is context  # certificates are still checked
