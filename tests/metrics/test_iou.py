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
