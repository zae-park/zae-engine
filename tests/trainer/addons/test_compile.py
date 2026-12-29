"""Models of torch.compile. Most tests use aot_eager, which captures the graphs but needs no C++ compiler."""

import sys

import pytest
import torch

from zae_engine.models import CNNBase
from zae_engine.nn_night import BasicBlock
from zae_engine.trainer import Trainer
from zae_engine.trainer._checkpoint import load_model_state, model_state
from zae_engine.trainer.addons import PrecisionMixerAddon, StateManagerAddon

CPU = torch.device("cpu")
DATA = [(torch.randn(4, 3, 8, 8, generator=torch.Generator().manual_seed(i)), torch.arange(4) % 2) for i in range(2)]


class Classifier(Trainer):
    def train_step(self, batch):
        logits = self.model(batch[0])
        return {"loss": torch.nn.functional.cross_entropy(logits, batch[1]), "output": logits}

    test_step = train_step


def plain(seed=0):
    torch.manual_seed(seed)
    return CNNBase(BasicBlock, ch_in=3, ch_out=2, width=4, layers=[1])


def whole(model, backend="aot_eager"):
    return torch.compile(model, backend=backend)


def part(model):
    model.stem = whole(model.stem)  # only one layer of the model
    return model


def in_place(model):
    model.compile(backend="aot_eager")
    return model


COMPILERS = [whole, part, in_place]


def train(model, path, epochs=2, resume=False, **options):
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)
    cls = Classifier.add_on(PrecisionMixerAddon, StateManagerAddon)
    trainer = cls(model, CPU, "train", optimizer, save_path=str(path), log_bar=False, checkpoint_every=1, **options)
    if resume:
        trainer.load_checkpoint()
    trainer.run(epochs, DATA, DATA)
    return trainer


def assert_same(first, second):
    first, second = model_state(first), model_state(second)
    assert first.keys() == second.keys()
    for key in first:
        torch.testing.assert_close(first[key], second[key], rtol=1e-4, atol=1e-5, msg=key)


@pytest.mark.parametrize("save_format", ["ckpt", "safetensor"])
@pytest.mark.parametrize("compiler", COMPILERS)
def test_files_fit_both_the_compiled_and_the_original_model(tmp_path, compiler, save_format):
    expected = train(plain(), tmp_path / "plain", save_format=save_format)
    actual = train(compiler(plain()), tmp_path / "compiled", save_format=save_format)
    assert_same(expected.model, actual.model)
    names = plain().state_dict().keys()
    actual.save_model(str(tmp_path / f"model.{save_format}"))
    for source, target in ((actual, plain(1)), (expected, compiler(plain(1)))):
        loaded = train(target, tmp_path / "other", epochs=0, save_format=save_format)
        loaded.save_path = source.save_path
        loaded.load_state()  # strict
        assert model_state(loaded.model).keys() == names
    if save_format == "ckpt":
        plain().load_state_dict(torch.load(tmp_path / "model.ckpt", weights_only=True))
        for source, target in ((actual, plain(1)), (expected, compiler(plain(1)))):
            loaded = train(target, tmp_path / "other", epochs=0)
            loaded.apply_weights(f"{source.save_path}/resume.ckpt")
            assert_same(source.model, loaded.model)
    actual.apply_weights()  # the best weights in memory


@pytest.mark.parametrize("compiler", COMPILERS)
@pytest.mark.parametrize("compiled_first", [True, False])
def test_training_resumes_with_or_without_compilation(tmp_path, compiler, compiled_first):
    expected = train(plain(), tmp_path / "whole", epochs=3)
    first, second = (compiler(plain()), plain(1)) if compiled_first else (plain(), compiler(plain(1)))
    train(first, tmp_path / "parts", epochs=1)
    actual = train(second, tmp_path / "parts", epochs=2, resume=True)
    assert actual.progress_checker.completed_epochs == 3
    assert_same(expected.model, actual.model)


def test_files_with_the_names_of_earlier_versions(tmp_path):
    source = whole(plain())
    assert all(key.startswith("_orig_mod.") for key in source.state_dict())
    torch.save(source.state_dict(), tmp_path / "old.ckpt")
    for target in (plain(1), whole(plain(1))):
        train(target, tmp_path / "run", epochs=0).apply_weights(str(tmp_path / "old.ckpt"))
        assert_same(source, target)
    trainer = train(whole(plain()), tmp_path / "run", epochs=1)
    state = torch.load(tmp_path / "run" / "resume.ckpt", weights_only=True)
    state["model"] = {f"_orig_mod.{key}": value for key, value in state["model"].items()}
    torch.save(state, tmp_path / "run" / "resume.ckpt")
    for target in (plain(1), whole(plain(1))):
        assert_same(trainer.model, train(target, tmp_path / "run", epochs=0, resume=True).model)


def test_wrong_names_and_module_versions_are_kept():
    state = plain().state_dict()
    state["unknown.weight"] = state.pop(next(iter(state)))
    with pytest.raises(RuntimeError, match="unknown.weight"):
        load_model_state(whole(plain()), state)
    load_model_state(whole(plain()), state, strict=False)
    # Without the version, PyTorch accepts a BatchNorm state that lacks num_batches_tracked.
    norm = torch.nn.Sequential(torch.nn.BatchNorm1d(2))
    state = model_state(whole(norm))
    assert state._metadata["0"] == norm.state_dict()._metadata["0"]
    del state["0.num_batches_tracked"]
    with pytest.raises(RuntimeError, match="num_batches_tracked"):
        load_model_state(whole(norm), state)


def test_uncompiled_states_are_not_changed():
    class Unusual(torch.nn.Linear):
        def state_dict(self, *args, **kwargs):
            return {1: super().state_dict(*args, **kwargs)}

    assert list(model_state(Unusual(2, 2))) == [1]


@pytest.mark.skipif(sys.platform == "win32", reason="The default backend needs a C++ compiler")
def test_default_backend(tmp_path):
    expected = train(plain(), tmp_path / "plain")
    actual = train(whole(plain(), backend="inductor"), tmp_path / "compiled")
    assert_same(expected.model, actual.model)
