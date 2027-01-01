"""Trainer keeps little of each step, and everything that it kept before can still be used in the same way."""

import copy
import gc
import io
import pickle

import numpy as np
import pytest
import torch

from zae_engine.trainer import Trainer, _records


class Task(Trainer):
    def train_step(self, batch):
        return self.result(batch)

    test_step = train_step

    def result(self, batch):
        return {"loss": self.model(batch).square().mean(), "acc": torch.tensor(0.5)}


def build(result=None, **options):
    cls = type("Returning", (Task,), {"result": result}) if result else Task
    model = torch.nn.Linear(2, 1)
    return cls(model, "cpu", "train", torch.optim.SGD(model.parameters(), lr=1e-3), **options)


BATCH = torch.ones(4, 2)


def shown(trainer):
    return {k: v for k, v in trainer.print_log(1, 1).items() if k not in ("Batch", "LR")}


# Means


VALUES = {
    "float32": lambda i: torch.rand(()),
    "float64": lambda i: torch.rand((), dtype=torch.float64),
    "integer tensor": lambda i: torch.tensor(i),
    "boolean tensor": lambda i: torch.tensor(i % 3 == 0),
    "one element": lambda i: torch.rand(1),
    "matrix": lambda i: torch.rand(3, 2),
    "python": lambda i: i / 7,
    "mixed numbers": lambda i: i if i % 2 else i / 3,
    "bool": lambda i: i % 2 == 0,
    "numpy number": lambda i: np.float32(i / 7),
    "numpy integer": lambda i: np.int64(i),
    "array": lambda i: np.arange(4) * i,
    "nested list": lambda i: [i, i + 1.5],
    "nan": lambda i: float("nan") if i == 5 else 1.0,
    "inf": lambda i: torch.tensor(float("inf") if i == 5 else 1.0),
}


@pytest.mark.parametrize("name", VALUES)
def test_shown_means_are_those_of_the_whole_list(name):
    trainer = build()
    for i in range(40):
        trainer.logging({"value": VALUES[name](i)})
        expected = np.mean(trainer.log_train["value"])
        assert float(shown(trainer)["value"]) == pytest.approx(float(expected), abs=2e-6, rel=1e-6, nan_ok=True)


@pytest.mark.parametrize("value", [None, "text", {"a": 1}])
def test_values_without_a_mean_fail_as_before(value):
    trainer = build()
    trainer.logging({"value": value})
    for _ in range(2):
        with pytest.raises(TypeError):
            trainer.print_log(1, 1)


def test_complex_values_are_shown():
    trainer = build()
    trainer.logging({"value": 1 + 2j})
    assert shown(trainer) == {"value": "1.000000+2.000000j"}


def test_means_follow_changed_lists():
    trainer = build()
    log = trainer.log_train["value"]
    log.extend([1.0, 2.0, 3.0])
    assert shown(trainer)["value"] == "2.000000"
    log.pop()
    assert shown(trainer)["value"] == "1.500000"
    log[:] = [5.0, 7.0, 9.0]
    assert shown(trainer)["value"] == "7.000000"
    trainer.log_train["value"] = [4]
    assert shown(trainer)["value"] == "4.000000"
    trainer.log_train.clear()
    trainer.logging({"value": 8})
    assert shown(trainer)["value"] == "8.000000"
    trainer.log_reset()
    trainer.logging({"value": 1})
    assert shown(trainer)["value"] == "1.000000"
    trainer.toggle("test")
    trainer.logging({"value": 3})
    assert shown(trainer)["value"] == "3.000000"


def test_a_step_reads_only_new_values(monkeypatch):
    read = []
    original = _records._sum_and_count
    monkeypatch.setattr(_records, "_sum_and_count", lambda value: read.append(1) or original(value))
    build(log_bar=False).run(2, [BATCH] * 50, [BATCH] * 10)
    assert len(read) == 2 * (50 + 10) * 2  # epochs, batches, logged values


# Losses


def test_history_is_the_same_list_as_before():
    trainer = build()
    seen = []
    trainer.result = lambda batch: {"loss": seen.append(torch.rand(())) or seen[-1] * trainer.model.weight.sum()}
    trainer.run(2, [BATCH] * 5, [BATCH])
    assert isinstance(trainer.__dict__["loss_history_train"], _records.PackedLosses)
    history = trainer.get_loss_history("train")
    assert type(history) is list and len(history) == 10 and len(trainer.get_loss_history("test")) == 2
    assert all(type(x) is torch.Tensor and x.dtype == torch.float32 and x.ndim == 0 for x in history)
    assert history is trainer.loss_history_train is trainer.get_loss_history()
    trainer.run(1, [BATCH] * 3)
    assert len(history) == 13  # the list that was read before continues
    history[0].add_(1)
    assert history[1].untyped_storage().nbytes() == 4
    history.clear()
    trainer.run(1, [BATCH])
    assert len(trainer.loss_history_train) == 1
    trainer.loss_history_train = mine = []
    trainer.run(1, [BATCH])
    assert trainer.loss_history_train is mine and len(mine) == 1


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_losses_keep_their_exact_value_and_type(dtype):
    trainer = build()
    losses = [*torch.rand(50, dtype=dtype), torch.tensor(float("inf"), dtype=dtype), torch.tensor(1e-7, dtype=dtype)]
    for loss in losses:
        trainer.logging({"loss": loss})
    history = trainer.loss_history_train
    assert [x.dtype for x in history] == [dtype] * 52 and torch.equal(torch.stack(history), torch.stack(losses))


@pytest.mark.parametrize(
    "other", [0.25, np.float32(2), torch.tensor([1.0]), torch.tensor(1), torch.tensor(1.0).double()]
)
def test_other_losses_are_kept_as_they_are(other):
    trainer = build()
    first = torch.tensor(1.5)
    for loss in (first, other, first):
        trainer.logging({"loss": loss})
    history = trainer.loss_history_train
    assert len(history) == 3 and type(history[1]) is type(other)
    assert getattr(history[1], "dtype", None) == getattr(other, "dtype", None)
    assert np.shape(history[1]) == np.shape(other) and history[0] == first


def test_history_read_in_inference_mode_can_be_trained_on():
    trainer = build()
    trainer.run(1, [BATCH] * 2)
    with torch.inference_mode():
        history = trainer.loss_history_train
    weight = torch.ones((), requires_grad=True)
    (history[0] * weight).backward()
    assert weight.grad == history[0]


def test_history_ignores_the_default_device():
    trainer = build()
    trainer.logging({"loss": torch.tensor(1.0)})
    with torch.device("meta"):
        assert trainer.loss_history_train[0].device.type == "cpu"


@pytest.mark.parametrize("way", ["deepcopy", "pickle", "save"])
def test_copies_of_a_trainer_keep_the_history(way):
    trainer = Task(torch.nn.Linear(2, 1), "cpu", "test", None)
    trainer.run(1, [BATCH] * 3)
    if way == "deepcopy":
        other = copy.deepcopy(trainer)
    elif way == "pickle":
        other = pickle.loads(pickle.dumps(trainer))
    else:
        file = io.BytesIO()
        torch.save(trainer, file)
        file.seek(0)
        other = torch.load(file, weights_only=False)
    other.run(1, [BATCH])
    assert len(other.loss_history_test) == 4 and len(trainer.loss_history_test) == 3


def test_trainers_of_older_versions_continue():
    trainer = build()
    old = [torch.tensor(1.0)]
    trainer.__dict__["loss_history_train"] = old  # as in a pickled trainer
    del trainer.__dict__["loss_history_test"]
    trainer.__dict__.pop("_shown_means", None)
    assert trainer.loss_history_train is old and not hasattr(trainer, "loss_history_test")
    trainer.run(1, [BATCH])
    assert len(old) == 2


# Parts of larger tensors


def held(values):
    return sum({v.untyped_storage().data_ptr(): v.untyped_storage().nbytes() for v in values}.values())


def test_a_part_does_not_keep_the_whole_tensor():
    def result(self, batch):
        output = torch.arange(4000.0).reshape(4, 1000)
        return {"loss": self.model(batch).mean(), "first": output[1, 2:6], "cross": output.T[:2], "one": output[3, 3]}

    trainer = build(result)
    trainer.run(1, [BATCH] * 2)
    log = trainer.log_train
    assert torch.equal(log["first"][0], torch.arange(1002.0, 1006.0))
    assert torch.equal(log["cross"][1], torch.tensor([[0.0, 1000, 2000, 3000], [1, 1001, 2001, 3001]]))
    assert log["one"][0] == 3003
    for key, size in (("first", 16), ("cross", 32), ("one", 4)):
        assert log[key][0].untyped_storage().nbytes() == size


def test_nothing_is_copied_if_the_whole_tensor_stays():
    output = torch.rand(4, 1000)
    trainer = build()
    trainer.logging({"output": output, "flat": output.view(-1), "most": output[1:], "wide": output[:1].expand(8, 1000)})
    values = [trainer.log_train[k][0] for k in ("output", "flat", "most", "wide")]
    assert held(values) == output.untyped_storage().nbytes()
    parts = torch.rand(2, 500)
    trainer.logging({"a": parts[0], "b": parts[1]})
    assert trainer.log_train["a"][0].data_ptr() == parts.data_ptr()


@pytest.mark.parametrize("value", [torch.eye(3).to_sparse(), torch.empty(0), (torch.ones(2), 1), None, "a", {"a": 1}])
def test_other_values_are_logged_unchanged(value):
    trainer = build()
    trainer.logging({"output": value})
    logged = trainer.log_train["output"][0]
    assert type(logged) is type(value)
    if isinstance(value, torch.Tensor):
        assert logged.layout == value.layout and logged.shape == value.shape
    else:
        assert logged is value


def test_an_epoch_releases_its_values():
    counts = []

    class Counting(Task):
        def metric_on_epoch_end(self):
            gc.collect()
            counts.append(sum(type(x) is torch.Tensor and x.shape == (7, 3) for x in gc.get_objects()))
            return {}

    model = torch.nn.Linear(2, 1)
    trainer = Counting(model, "cpu", "train", torch.optim.SGD(model.parameters(), lr=1e-3))
    trainer.result = lambda batch: {"loss": model(batch).mean(), "values": torch.rand(7, 3)}
    trainer.run(3, [BATCH] * 5)
    assert counts == [5, 5, 5]
