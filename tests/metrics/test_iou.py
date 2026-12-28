import numpy as np
import pytest
import torch

from zae_engine.metrics.iou import giou, miou


def test_miou_returns_one_score_per_sample():
    labels = torch.tensor([[0, 1], [0, 1]])
    predictions = torch.tensor([[0, 1], [1, 0]])
    torch.testing.assert_close(miou(labels, predictions), torch.tensor([1.0, 0.0]))


def test_giou_returns_optional_iou_for_identical_intervals():
    intervals = torch.tensor([[1, 4], [2, 7]])
    generalized, overlap = giou(intervals, intervals, iou=True)
    torch.testing.assert_close(generalized, torch.ones(2))
    torch.testing.assert_close(overlap, torch.ones(2))


@pytest.mark.parametrize(
    "first, second, expected",
    [
        ([0, 0, 0, 0], [0, 0, 1, 1], 1 / 4),  # the highest class counts
        ([0, 1, 1, 1], [0, 1, 2, 2], 4 / 9),
        ([0, 0], [0, 0], 1),
        ([3, 3], [3, 3], 1),  # classes that do not occur are left out
        ([0, 1], [1, 0], 0),
    ],
)
def test_miou_averages_the_classes_that_occur(first, second, expected):
    for convert in (np.array, torch.tensor):
        torch.testing.assert_close(miou(convert(first), convert(second)), torch.tensor([float(expected)]))


def test_miou_of_images_is_the_one_of_their_pixels():
    first, second = torch.randint(0, 4, (2, 3, 5, 6)).unbind()
    torch.testing.assert_close(miou(first, second), miou(first.flatten(1), second.flatten(1)))


@pytest.mark.parametrize(
    "first, second, overlap, generalized",
    [
        ([0, 10], [20, 30], 0, -1 / 3),
        ([0, 10], [10, 20], 0, 0),
        ([0, 10], [2, 4], 1 / 5, 1 / 5),
        ([0, 10], [5, 15], 1 / 3, 1 / 3),
        ([0.2, 0.6], [0.4, 0.8], 1 / 3, 1 / 3),
        ([3, 3], [3, 3], 0, 0),
    ],
)
def test_giou_of_intervals(first, second, overlap, generalized):
    expected = torch.tensor([float(generalized)]), torch.tensor([float(overlap)])
    for a, b in ((first, second), (second, first)):
        torch.testing.assert_close(giou(torch.tensor(a), torch.tensor(b), iou=True), expected)
        torch.testing.assert_close(giou(np.array(a), np.array(b)).float(), expected[0])
