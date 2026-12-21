import torch

from zae_engine.loss.iou import GIoU, mIoU


def test_miou_averages_across_samples():
    labels = torch.tensor([[0, 1], [0, 1]])
    predictions = torch.tensor([[0, 1], [1, 0]])
    torch.testing.assert_close(mIoU(predictions, labels), torch.tensor(0.5))


def test_giou_loss_for_identical_intervals():
    intervals = torch.tensor([[1, 4], [2, 7]])
    torch.testing.assert_close(GIoU(intervals, intervals), torch.tensor(0.0))
