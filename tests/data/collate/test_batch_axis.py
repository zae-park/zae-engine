"""Collation keeps the relation between samples, chunks and labels."""

import pytest
import torch

from zae_engine.data import CollateBase, UnifiedChunker


@pytest.mark.parametrize("n", [1, 2])
@pytest.mark.parametrize("shape, expected", [((), ()), ((1,), ()), ((8,), (8,)), ((1, 8), (8,))])
def test_labels_keep_the_batch_axis(n, shape, expected):
    batch = CollateBase(aux_key=[])([{"x": torch.rand(1, 8), "y": torch.rand(shape)} for _ in range(n)])
    assert batch["x"].shape == (n, 1, 8)
    assert batch["y"].shape == (n, *expected)


def test_chunks_of_a_batch_keep_their_labels():
    x = torch.arange(32.0).reshape(2, 16)
    batch = UnifiedChunker(4)({"x": x, "y": torch.tensor([5, 6]), "fn": ["a", "b"]})
    assert batch["x"].shape == (8, 4)
    assert batch["y"].tolist() == [5] * 4 + [6] * 4
    assert batch["fn"] == ["a"] * 4 + ["b"] * 4


def test_labels_per_step_are_split_like_the_input():
    x = torch.arange(20.0).reshape(2, 10)
    batch = UnifiedChunker(4, overlap=1)({"x": x, "y": x.clone()})
    assert torch.equal(batch["x"], batch["y"])


def test_label_vectors_are_repeated_as_rows():
    y = torch.tensor([[1, 2, 3], [4, 5, 6]])
    batch = UnifiedChunker(4)({"x": torch.rand(2, 8), "y": y})
    assert batch["y"].tolist() == [[1, 2, 3]] * 2 + [[4, 5, 6]] * 2


@pytest.mark.parametrize("fn", ["name", ["name"]])
def test_name_of_a_single_signal(fn):
    assert UnifiedChunker(4)({"x": torch.rand(8), "fn": fn})["fn"] == ["name", "name"]
