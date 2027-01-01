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
    trainer.metric_on_epoch_end = dict  # somebody uses the outputs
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


# Outputs


def outputs(self, batch):
    number = len(self.log_train["loss"]) if self.mode == "train" else 0
    return {"loss": self.model(batch).mean(), "output": torch.full((100, 10), float(number)), "label": np.arange(4)}


def using(result=outputs, **options):
    class Using(Task):
        seen = ()

        def metric_on_epoch_end(self):
            log = self._current_log()
            self.seen = (*self.seen, (self.mode, list(log["output"]), list(log["label"])))
            return {"total": float(sum(x.sum() for x in log["output"]))}

    Using.result = result
    model = torch.nn.Linear(2, 1)
    return Using(model, "cpu", "train", torch.optim.SGD(model.parameters(), lr=1e-3), **options)


@pytest.fixture
def small_limit(monkeypatch):
    """Move outputs to files early, and count the files."""
    files = []
    original = _records.OutputStore._write
    monkeypatch.setattr(_records.OutputStore, "limit", 10_000)
    monkeypatch.setattr(_records.OutputStore, "reserve", 0)
    monkeypatch.setattr(
        _records.OutputStore, "_write", staticmethod(lambda *a: files.append(len(a[1])) or original(*a))
    )
    return files


@pytest.mark.parametrize("mode", ["train", "valid", "test"])
def test_outputs_are_kept_only_for_a_metric(mode):
    trainer = build(outputs)
    if mode == "test":
        trainer.toggle("test")
    trainer.run(1, [BATCH] * 3, [BATCH] * 2 if mode == "valid" else None)
    log = trainer.log_train if mode == "train" else trainer.log_test
    assert set(log) == {"loss"} and len(log["loss"]) == (2 if mode == "valid" else 3)
    with pytest.warns(UserWarning, match="'output' were not kept.*inference"):
        assert log["output"] == []
    with pytest.warns(UserWarning, match="'label' were not kept"):
        assert log.get("label") is None
    assert set(log) == {"loss"}
    if mode != "valid":  # the trainer is back in the train mode then
        assert shown(trainer)["label"] == "1.500000"


def test_a_metric_gets_every_output():
    trainer = using()
    trainer.run(2, [BATCH] * 3, [BATCH] * 2)
    assert [(mode, len(x), len(y)) for mode, x, y in trainer.seen] == [("train", 3, 3), ("test", 2, 2)] * 2
    assert trainer.train_metrics["total"] == 3000.0


def test_user_add_ons_get_the_outputs_and_own_add_ons_do_not_need_them(tmp_path):
    from zae_engine.trainer.addons import LifecycleAddon, StateManagerAddon

    lengths = []

    class Reading(LifecycleAddon):
        def on_epoch_commit(self, trainer, context):
            lengths.append(len(trainer.log_train["output"]))

    for add_ons, expected in (((Reading,), [2]), ((Reading, StateManagerAddon), [2, 2])):
        model = torch.nn.Linear(2, 1)
        options = {"save_path": str(tmp_path)} if len(add_ons) > 1 else {}
        cls = type("Adding", (Task,), {"result": outputs}).add_on(*add_ons)
        cls(model, "cpu", "train", torch.optim.SGD(model.parameters(), lr=1e-3), **options).run(1, [BATCH] * 2)
        assert lengths == expected


def test_outputs_outside_of_run_and_of_inference_are_kept():
    trainer = build(outputs)
    assert len(trainer.inference([BATCH] * 3)) == 3
    trainer.toggle("train")
    trainer.run_epoch([BATCH] * 2)
    assert len(trainer.log_train["output"]) == 2
    trainer.run_batch(BATCH)
    assert len(trainer.log_train["output"]) == 3


def test_a_batch_with_one_value_does_not_remain_alone():
    sizes = iter([4, 1, 1, 2])
    trainer = build(lambda self, batch: {"loss": self.model(batch).mean(), "label": torch.ones(next(sizes)) * 2})
    trainer.run(1, [BATCH] * 2)
    assert set(trainer.log_train) == {"loss"}
    trainer.run(1, [BATCH] * 2)
    assert set(trainer.log_train) == {"loss"} and shown(trainer)["label"] == "2.000000"


def test_losses_of_every_shape_are_kept():
    trainer = build(
        lambda self, batch: {"loss": self.model(batch)[:, 0] if self.mode == "test" else self.model(batch).mean()}
    )
    trainer.run(1, [BATCH] * 2, [BATCH] * 2)
    assert trainer.log_test["loss"][0].shape == (4,) and trainer.loss_buffer < torch.inf


def test_dropped_values_survive_copies():
    trainer = build(outputs)
    trainer.run(1, [BATCH])
    for log in (
        copy.deepcopy(trainer.log_train),
        copy.copy(trainer.log_train),
        pickle.loads(pickle.dumps(trainer.log_train)),
    ):
        assert type(log) is _records.StepLog and set(log) == {"loss"} and log.dropped == trainer.log_train.dropped
    trainer.log_train.copy().clear()
    assert trainer.log_train.dropped


def test_many_outputs_move_to_files(small_limit):
    trainer = using()
    trainer.run(1, [BATCH] * 10, [BATCH] * 4)
    (_, output, label), (_, tested, _) = trainer.seen
    assert small_limit == [5, 6, 6, 5]  # values of 4000 and 32 bytes, until they reach 10000
    assert all(type(x) is torch.Tensor and x.shape == (100, 10) and x.dtype == torch.float32 for x in output)
    assert [x.mean().item() for x in output] == [float(i) for i in range(10)]
    assert all(type(x) is np.ndarray and x.tolist() == [0, 1, 2, 3] for x in label)
    assert torch.cat(output).shape == (1000, 10) and len(tested) == 4
    output[0].add_(5)  # like other tensors
    label[0] += 1
    assert output[0].min() == 5 and label[0][0] == 1 and output[1].max() == 1


def test_means_are_not_counted_again_after_moving(small_limit, monkeypatch):
    read = []
    original = _records._sum_and_count
    monkeypatch.setattr(_records, "_sum_and_count", lambda value: read.append(1) or original(value))
    using(log_bar=False).run(1, [BATCH] * 20)
    assert small_limit and len(read) == 20 * 2  # loss and label


@pytest.mark.parametrize(
    "value",
    [
        torch.arange(6).reshape(2, 3).t(),
        torch.rand(3, 4, dtype=torch.bfloat16),
        torch.tensor([True, False, True]),
        torch.view_as_complex(torch.rand(4, 2)).conj(),
        torch.rand(1, 5).expand(3, 5),
        np.asfortranarray(np.arange(6.0).reshape(2, 3)),
        np.array(["a", "bcd"]),
        np.arange(10)[::2],
    ],
)
def test_files_keep_values_exactly(value, small_limit):
    store, values = _records.OutputStore(), [value, value]
    store.pending = [(values, 0, value)]
    assert store.move()
    (loaded, original), module = values, torch if isinstance(value, torch.Tensor) else np
    assert loaded is not original and type(loaded) is type(value)
    assert loaded.dtype == value.dtype and loaded.shape == value.shape and bool((loaded == value).all())
    assert module.stack([loaded, loaded]).shape == (2, *value.shape)


@pytest.mark.parametrize("problem", ["full", "error", "no directory"])
def test_without_a_file_outputs_stay_in_memory(problem, small_limit, monkeypatch):
    def fail(*_):
        raise OSError(28, "No space left on device")

    if problem == "full":
        monkeypatch.setattr(_records.OutputStore, "reserve", 2**62)
    elif problem == "error":
        monkeypatch.setattr(_records.OutputStore, "_write", staticmethod(fail))
    else:
        monkeypatch.setattr(_records, "temporary_directory", lambda: None)
    trainer = using()
    with pytest.warns(UserWarning, match="stay in main memory") as caught:
        trainer.run(2, [BATCH] * 10)
    assert len(caught) == 1 and len(trainer.seen[0][1]) == 10


def test_a_disk_that_will_be_full_is_announced(small_limit, monkeypatch):
    usage = type("Usage", (), {"free": 50_000})
    monkeypatch.setattr(_records.shutil, "disk_usage", lambda path: usage)
    with pytest.warns(UserWarning, match="will probably not fit"):
        using().run(1, [BATCH] * 100)


@pytest.mark.skipif(__import__("sys").platform != "linux", reason="Reads the memory of a Linux process.")
def test_main_memory_stays_limited(monkeypatch):
    def own():
        status = dict(line.split(":", 1) for line in open("/proc/self/status"))
        return int(status["RssAnon"].split()[0]) / 1024

    def result(self, batch):  # 2 MB, next to small values that scatter the memory
        return {"loss": self.model(batch).mean(), "output": torch.ones(8, 2**16), "name": torch.ones(3)}

    class Using(Task):
        def metric_on_epoch_end(self):
            used.append(own() - start)
            return {"mean": float(np.mean([x.mean() for x in self.log_train["output"]]))}

    monkeypatch.setattr(_records.OutputStore, "limit", 32 * 2**20)
    Using.result, used = result, []
    model = torch.nn.Linear(2, 1)
    trainer = Using(model, "cpu", "train", torch.optim.SGD(model.parameters(), lr=1e-3))
    start = own()
    trainer.run(1, [BATCH] * 250)  # 500 MB
    assert trainer.train_metrics == {"mean": 1.0} and used[0] < 150


def test_directories_in_main_memory_are_not_used(monkeypatch, tmp_path):
    import psutil

    def mounts(*types):
        entry = type("Mount", (), {})
        result = []
        for path, kind in types:
            mount = entry()
            mount.mountpoint, mount.fstype = str(path), kind
            result.append(mount)
        monkeypatch.setattr(psutil, "disk_partitions", lambda all: result)

    monkeypatch.setattr(_records.tempfile, "gettempdir", lambda: str(tmp_path))
    mounts((tmp_path.anchor, "ext4"))
    assert _records.temporary_directory() == str(tmp_path)
    mounts((tmp_path.anchor, "ext4"), (tmp_path, "tmpfs"))
    assert _records.temporary_directory() in (None, "/var/tmp")
    mounts((tmp_path.anchor, "tmpfs"))
    assert _records.temporary_directory() is None


def test_inference_during_an_epoch_keeps_its_outputs_apart(small_limit):
    from zae_engine.trainer.addons import LifecycleAddon

    class Infer(LifecycleAddon):
        def on_batch_end(self, trainer, context):
            assert len(trainer.inference([BATCH] * 2)) == 2

    trainer = using()
    cls = type(trainer).add_on(Infer)
    trainer = cls(trainer.model, "cpu", "train", trainer.optimizer)
    trainer.run(1, [BATCH] * 10)
    train = [x for mode, x, _ in trainer.seen if mode == "train"]
    assert len(train) == 1 and len(train[0]) == 10 and small_limit == [5, 6, 6]


@pytest.mark.skipif(not __import__("os").path.exists("/proc/self/fd"), reason="Reads the open files of Linux.")
def test_files_disappear_with_their_outputs(small_limit, monkeypatch, tmp_path):
    import os

    def files():
        links = [f"/proc/self/fd/{fd}" for fd in os.listdir("/proc/self/fd")]
        return sum(str(tmp_path) in os.readlink(link) for link in links if os.path.lexists(link))

    monkeypatch.setattr(_records, "temporary_directory", lambda: str(tmp_path))
    trainer = using()
    trainer.run(1, [BATCH] * 10)
    assert files() and not list(tmp_path.iterdir())
    trainer.seen = ()
    trainer.log_reset()
    gc.collect()
    assert files() == 0
