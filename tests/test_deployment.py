import json
import subprocess
import sys

import pytest
import torch
from torch import nn

import zae_engine.deployment as deployment
from zae_engine.deployment import export_onnx
from zae_engine.models import VAE, CNNBase, EncoderBase
from zae_engine.models.converter import DimConverter
from zae_engine.models.foundations import resnet18, unet_brain
from zae_engine.nn_night import BasicBlock, DynOPool1d, DynOPool2d, Inv2d

IMAGE = {0: "batch", 2: "height", 3: "width"}


def test_missing_packages_are_named(monkeypatch, tmp_path):
    monkeypatch.setattr(deployment, "find_spec", lambda name: None if name == "onnxscript" else name)
    with pytest.raises(ImportError, match=r'^onnxscript not found.*pip install "zae-engine\[onnx\]"'):
        export_onnx(nn.Linear(2, 2), torch.ones(1, 2), tmp_path / "model.onnx")


onnxruntime = pytest.importorskip("onnxruntime", reason='Requires pip install "zae-engine[onnx]".')


def session(path):
    return onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])


def cnn_1d():
    return DimConverter(CNNBase(BasicBlock, 1, 9, 16, [2, 2, 2, 2])).convert("2d -> 1d")


MODELS = {
    "resnet18": (resnet18, (2, 3, 64, 64), IMAGE, (3, 3, 96, 80)),
    "unet_brain": (unet_brain, (1, 3, 32, 32), IMAGE, (2, 3, 48, 64)),
    "1D CNN": (cnn_1d, (1, 1, 512), {0: "batch", 2: "length"}, (2, 1, 1000)),
    "Inv2d": (lambda: Inv2d(8, 2, 3, stride=2), (2, 8, 16, 16), IMAGE, (1, 8, 24, 10)),
    "DynOPool2d": (lambda: DynOPool2d((0.43, 1.3)), (1, 2, 16, 20), {0: "batch"}, (3, 2, 16, 20)),
    "DynOPool1d twice": (lambda: nn.Sequential(DynOPool1d(0.7), DynOPool1d(0.3)), (2, 2, 40), {0: "batch"}, (1, 2, 40)),
}


@pytest.mark.parametrize("name", MODELS)
def test_file_equals_model(name, tmp_path):
    torch.manual_seed(0)
    build, shape, axes, other = MODELS[name]
    model, path = build(), tmp_path / "new" / "model.onnx"
    model.train()
    x, y = torch.randn(shape), torch.randn(other)
    argument = "input" if name.startswith("DynOPool1d") else "x"
    difference = export_onnx(model, x, path, dynamic_axes={argument: axes}, check_inputs=[y])
    assert difference < 1e-4 and model.training and [file.name for file in path.parent.iterdir()] == ["model.onnx"]
    model.eval()
    for value in (x, y):
        found = session(path).run(["output"], {argument: value.numpy()})[0]
        with torch.no_grad():
            torch.testing.assert_close(torch.from_numpy(found), model(value), atol=1e-4, rtol=1e-3)


def test_named_inputs_with_mask(tmp_path):
    torch.manual_seed(0)
    model, path = EncoderBase(16, 2, dim_feedforward=32, num_heads=2), tmp_path / "model.onnx"
    mask = torch.zeros(2, 6, dtype=torch.bool)
    mask[1, 4:] = True
    inputs = {"src": torch.randn(2, 6, 16), "src_key_padding_mask": mask}
    axes = {name: {0: "batch", 1: "length"} for name in inputs}
    longer = {"src": torch.randn(3, 9, 16), "src_key_padding_mask": torch.rand(3, 9) > 0.8}
    longer["src_key_padding_mask"][:, 0] = False
    export_onnx(model, inputs, path, dynamic_axes=axes, check_inputs=[longer], output_names=["feature"])
    assert {i.name: i.shape for i in session(path).get_inputs()} == {
        "src": ["batch", "length", 16],
        "src_key_padding_mask": ["batch", "length"],
    }
    assert [o.name for o in session(path).get_outputs()] == ["feature"]


def test_file_runs_without_pytorch_and_zae_engine(tmp_path):
    path = tmp_path / "model.onnx"
    metadata = {"mean": [0.5, 0.25], "classes": ["고양이", "dog"], "note": "RGB"}
    export_onnx(nn.Linear(2, 3), torch.ones(1, 2), path, metadata=metadata)
    code = """
import json, sys, numpy, onnxruntime
session = onnxruntime.InferenceSession(sys.argv[1], providers=["CPUExecutionProvider"])
assert session.run(None, {"input": numpy.ones((5, 2), "float32")})[0].shape == (5, 3)
assert not {"torch", "zae_engine"} & set(sys.modules)
print(json.dumps({k: json.loads(v) for k, v in session.get_modelmeta().custom_metadata_map.items()}))
"""
    result = subprocess.run([sys.executable, "-I", "-c", code, str(path)], capture_output=True, text=True, check=True)
    assert json.loads(result.stdout) == metadata


def test_wrapped_models_and_second_file(tmp_path, monkeypatch):
    model = nn.Sequential(nn.Linear(4, 64), torch.compile(nn.Linear(64, 2)))
    monkeypatch.setattr(deployment, "_SINGLE_FILE_LIMIT", 100)
    path = tmp_path / "model.onnx"
    for wrapped in (model, torch.compile(model), nn.DataParallel(model)):
        export_onnx(wrapped, torch.randn(2, 4), path)
        assert {file.name for file in tmp_path.iterdir()} == {"model.onnx", "model.onnx.data"}
    assert hasattr(model[1], "_orig_mod")


class Pair(nn.Module):
    def forward(self, a, b):
        return {"sum": a + b, "rest": (a - b,)}


def test_several_inputs_and_outputs(tmp_path):
    path = tmp_path / "model.onnx"
    export_onnx(Pair(), (torch.ones(2, 3), torch.ones(2, 3)), path)
    assert [i.name for i in session(path).get_inputs()] == ["a", "b"]
    assert [o.name for o in session(path).get_outputs()] == ["output_0", "output_1"]


class ByTraining(nn.Module):
    """Computes something else during export, like a branch that depends on values."""

    def forward(self, x):
        return x + 1 if torch.compiler.is_exporting() else x


def test_failures_keep_the_former_file(tmp_path):
    path, x = tmp_path / "model.onnx", torch.randn(2, 4)
    path.write_text("former")
    vae = VAE(BasicBlock, 1, 1, 8, [1, 1], encoder_output_shape=[16, 4, 4], latent_dim=4)
    cases = [
        (ByTraining(), x, {}, "differs from PyTorch by up to 1"),
        (vae, torch.randn(2, 1, 16, 16), {}, "random"),
        (DynOPool2d(), torch.randn(2, 1, 8, 8), {"dynamic_axes": {"x": IMAGE}}, "fixed input size"),
        (nn.Linear(4, 2), x, {"dynamic_axes": {}, "check_inputs": [x[:1]]}, "cannot run inputs of the shapes"),
    ]
    for model, inputs, options, message in cases:
        with pytest.raises(RuntimeError, match=message):
            export_onnx(model, inputs, path, **options)
    for options, message in (
        ({"dynamic_axes": {"y": {}}}, "dynamic_axes"),
        ({"output_names": ["a", "b"]}, "1 outputs"),
    ):
        with pytest.raises(ValueError, match=message):
            export_onnx(nn.Linear(4, 2), x, path, **options)
    with pytest.raises(ValueError, match="2 inputs"):
        export_onnx(nn.Linear(4, 2), (x, x), path)
    with pytest.raises(TypeError, match="inputs must be"):
        export_onnx(nn.Linear(4, 2), [1], path)
    with pytest.raises(TypeError, match="JSON"):
        export_onnx(nn.Linear(4, 2), x, path, metadata={"mean": x})
    assert path.read_text() == "former" and [file.name for file in tmp_path.iterdir()] == ["model.onnx"]


class Named(nn.Module):
    """Returns a dictionary, whose keys are not in alphabetical order and repeat the name of the input."""

    def forward(self, x):
        return {"score": x.sum(1), "label": x.argmax(1), "x": x * 2}


def test_dictionary_keys_name_the_outputs(tmp_path):
    x = torch.randn(2, 5)
    path = tmp_path / "model.onnx"
    export_onnx(Named(), x, path)
    session = onnxruntime.InferenceSession(path)
    assert [output.name for output in session.get_outputs()] == ["score", "label", "output_x"]
    for name, expected in zip(("score", "label", "output_x"), Named()(x).values()):
        torch.testing.assert_close(torch.from_numpy(session.run([name], {"x": x.numpy()})[0]), expected)
    export_onnx(Named(), x, path, output_names=["a", "b", "c"])
    with pytest.raises(ValueError, match="in this order"):
        export_onnx(Named(), x, path, output_names=["label", "score", "output_x"])


@pytest.mark.parametrize("dtype, message", [(torch.bfloat16, "float inputs"), (torch.float64, "torch.float64")])
def test_unsupported_precision_is_explained(tmp_path, dtype, message):
    model = nn.Conv1d(1, 2, 3).to(dtype)
    with pytest.raises((ValueError, RuntimeError), match=message) as error:
        export_onnx(model, torch.randn(2, 1, 8, dtype=dtype), tmp_path / "model.onnx")
    assert "model.float()" in str(error.value) and not list(tmp_path.iterdir())
