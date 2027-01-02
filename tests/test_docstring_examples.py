"""Every page of the public API has an example, and it gives the output that it shows."""

import ast
import doctest
import importlib
import importlib.util
import inspect
import re
import runpy
import textwrap
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).parents[1]
CATALOG = runpy.run_path(str(ROOT / "docs" / "api_catalog.py"))
SYMBOLS = [symbol[:2] for group in CATALOG["GROUPS"] for symbol in group[3]]
# These examples cannot run here. Other tests cover the code.
NOT_RUN = {
    "MultiGPUAddon": "starts processes, which need a script and GPUs",
    "WandBLoggerAddon": "needs an account of Weights & Biases",
    "bert_base": "downloads the tokenizer and weights",
}


@pytest.mark.parametrize("module, name", SYMBOLS, ids=[name for _, name in SYMBOLS])
@pytest.mark.filterwarnings("ignore")
def test_example_runs_as_shown(module, name, tmp_path, monkeypatch):
    if name == "export_onnx":
        pytest.importorskip("onnxruntime", reason="Requires the onnx extra.")
        pytest.importorskip("onnxscript", reason="Requires the onnx extra.")
    if name == "MLflowLoggerAddon":
        pytest.importorskip("mlflow", reason="Requires the mlflow extra.")
        monkeypatch.setenv("MLFLOW_DISABLE_TELEMETRY", "true")
    documentation = inspect.getdoc(getattr(importlib.import_module(module), name))
    assert "Examples\n--------\n" in documentation
    # Without names from outside, so that a copy of the example works.
    example = doctest.DocTestParser().get_doctest(documentation, {"__name__": "__main__"}, name, None, 0)
    assert example.examples
    skipped = [part for part in example.examples if part.options.get(doctest.SKIP)]
    assert len(skipped) == (len(example.examples) if name in NOT_RUN else 0)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    report = []
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        doctest.DocTestRunner(verbose=False).run(example, out=report.append)
    assert not report, "".join(report)


READMES = [*ROOT.glob("README*.md"), *(ROOT / "zae_engine").rglob("README*.md")]


@pytest.mark.parametrize("path", READMES, ids=lambda path: path.name)
def test_imports_of_the_readmes_work(path):
    for block in re.findall(r"```python\n(.*?)```", path.read_text(encoding="utf-8"), re.DOTALL):
        for node in ast.walk(ast.parse(textwrap.dedent(block))):
            if isinstance(node, ast.ImportFrom) and node.module.startswith("zae_engine"):
                module = importlib.import_module(node.module)
                assert not [alias.name for alias in node.names if not hasattr(module, alias.name)]
            elif isinstance(node, ast.ImportFrom):
                assert importlib.util.find_spec(node.module.split(".")[0]), node.module
