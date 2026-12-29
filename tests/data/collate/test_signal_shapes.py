"""Signals of a batch are processed independently, with labels and shapes that fit."""

import pytest
import torch

from zae_engine.data import Chunk, CollateBase, HotEncoder, SignalFilter, SignalScaler, Spliter, UnifiedChunker


def test_scaling_does_not_mix_signals():
    x = torch.tensor([[1.0, 2.0, 3.0], [10.0, 10.0, 10.0], [-4.0, 0.0, 4.0]])
    expected = torch.tensor([[0.0, 0.5, 1.0], [0.0, 0.0, 0.0], [0.0, 0.5, 1.0]])
    assert torch.equal(SignalScaler()({"x": x})["x"], expected)
    for signal, result in zip(x, expected):
        assert torch.equal(SignalScaler()({"x": signal})["x"], result)
        assert torch.equal(SignalScaler()({"x": signal[None]})["x"], result[None])


def test_filtering_a_batch_equals_filtering_each_signal():
    x = torch.randn(3, 200)
    fn = SignalFilter(fs=100, method="lowpass", cutoff=10)
    result = fn({"x": x.clone()})["x"]
    assert result.shape == x.shape
    assert torch.allclose(result, torch.cat([fn({"x": signal})["x"] for signal in x]), atol=1e-5)
    assert fn({"x": x[0]})["x"].shape == (1, 200)


@pytest.mark.parametrize("y", [torch.tensor(5), torch.tensor([5]), torch.tensor([1, 2, 3]), torch.tensor([[1, 2, 3]])])
def test_label_of_a_single_signal_is_repeated(y):
    batch = UnifiedChunker(4)({"x": torch.rand(10), "y": y})
    row = y if y.dim() == 0 or y.shape[0] != 1 else y[0]
    assert batch["x"].shape == (3, 4)
    assert torch.equal(batch["y"], torch.stack([row] * 3))


@pytest.mark.parametrize("length, chunks", [(1, 1), (2, 1), (3, 1), (4, 1), (5, 2), (6, 2), (7, 3)])
def test_short_signals_are_padded(length, chunks):
    x = torch.arange(1.0, length + 1)
    for batch in ({"x": x, "y": x, "fn": "a"}, {"x": x[None], "y": x[None], "fn": ["a"]}):
        batch = UnifiedChunker(4, overlap=2)(batch)
        assert batch["x"].shape == (chunks, 4) and torch.equal(batch["x"], batch["y"])
        assert batch["fn"] == ["a"] * chunks
        assert batch["x"][-1, -1] == length


def test_chunk_cuts_the_last_axis():
    x = torch.arange(20).reshape(2, 1, 10)
    assert torch.equal(Chunk(4)({"x": x})["x"], x[..., :8].reshape(-1, 4))


def test_splits_do_not_share_memory():
    x = torch.zeros(8)
    result = Spliter(chunk_size=4, overlapped=2)({"x": x})["x"]
    result[0] = 1
    assert x.sum() == 0 and result[1:].sum() == 0


def test_hot_encoder():
    with pytest.raises(IndexError):
        HotEncoder(3)({"y": torch.tensor([0, 3])})
    with pytest.warns(UserWarning, match="negative labels as zeros"):
        assert HotEncoder(3)({"y": torch.tensor([1, -1])})["y_hot"].tolist() == [[0, 1, 0], [0, 0, 0]]
    collator = CollateBase(y_key=["y", "y_hot"], aux_key=[], functions=[HotEncoder(3)])
    samples = [{"x": torch.rand(1, 4), "y": torch.tensor([i])} for i in (2, 0)]
    assert collator(samples)["y_hot"].tolist() == [[0, 0, 1], [1, 0, 0]]


def test_missing_values_do_not_affect_others():
    result = SignalScaler()({"x": torch.tensor([[0, 1, float("nan"), 4], [1, 2, 3, 5]])})["x"]
    assert result.nan_to_num(-1).tolist() == [[0, 0.25, -1, 1], [0, 0.25, 0.5, 1]]
    with pytest.raises(ValueError, match="infinity"):
        SignalScaler()({"x": torch.tensor([1, float("inf")])})


def test_columns_are_signals():
    x = torch.randn(50)
    fn = SignalFilter(fs=100, method="lowpass", cutoff=10)
    assert torch.equal(fn({"x": x[:, None]})["x"], fn({"x": x})["x"])
    assert torch.equal(SignalScaler()({"x": x[:, None]})["x"], SignalScaler()({"x": x})["x"])
    batch = torch.randn(3, 50)
    assert torch.equal(fn({"x": batch[..., None]})["x"], fn({"x": batch})["x"])
    assert fn({"x": torch.empty(0)})["x"].shape == (1, 0)


@pytest.mark.parametrize("dtype", [torch.bool, torch.uint8, torch.uint16, torch.int8, torch.int64, torch.float32])
def test_types_of_labels(dtype):
    assert HotEncoder(2)({"y": torch.tensor([1, 0]).to(dtype)})["y_hot"].tolist() == [[0, 1], [1, 0]]


@pytest.mark.parametrize("length", [1, 2, 3])
def test_split_of_short_signals(length):
    x = torch.arange(1.0, length + 1)
    result = Spliter(chunk_size=4, overlapped=2)({"x": x})["x"]
    assert result.tolist() == [[*x.tolist(), *[length] * (4 - length)]]
