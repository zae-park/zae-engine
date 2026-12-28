"""Losses have to train something."""

import pytest
import torch
import torch.nn.functional as F

from zae_engine.loss import GIoU, IoU, mse, soft_miou


def descend(loss, parameter, steps=200, lr=0.05):
    optimizer = torch.optim.Adam([parameter], lr=lr)
    first = loss().item()
    for _ in range(steps):
        optimizer.zero_grad()
        value = loss()
        value.backward()
        optimizer.step()
    return first, value.item()


def test_mse_has_the_gradient_of_pytorch():
    true, predict = torch.rand(4, 3), torch.rand(4, 3, requires_grad=True)
    loss = mse(true, predict)
    torch.testing.assert_close(loss, F.mse_loss(predict, true))
    (gradient,) = torch.autograd.grad(loss, predict)
    torch.testing.assert_close(gradient, torch.autograd.grad(F.mse_loss(predict, true), predict)[0])
    assert mse(torch.tensor([1, 3]), torch.tensor([3, 3])) == 2


def test_giou_moves_a_separate_interval_onto_the_target():
    true = torch.tensor([[0.0, 1.0]])
    predict = torch.tensor([[3.0, 4.0]], requires_grad=True)
    assert torch.autograd.grad(IoU(predict, true), predict)[0].abs().sum() == 0
    first, last = descend(lambda: GIoU(true, predict), predict)
    assert first == pytest.approx(1.5) and last < 0.2


def test_soft_miou_equals_the_labels_for_certain_predictions():
    true = torch.tensor([[0, 1, 1, 1], [0, 0, 1, 1]])
    predict = torch.tensor([[0, 1, 0, 0], [0, 0, 1, 1]])
    expected = 1 - ((1 / 3 + 1 / 3) / 2 + 1) / 2
    assert soft_miou(F.one_hot(predict, 2).movedim(-1, 1).float(), true).item() == pytest.approx(expected)
    assert soft_miou(F.one_hot(true, 5).movedim(-1, 1).float(), true) == 0
    assert soft_miou(F.one_hot(true[:, 0], 3).float(), true[:, 0]) == 0


def test_soft_miou_trains():
    torch.manual_seed(0)
    true, logits = torch.randint(0, 3, (2, 4, 4)), torch.zeros(2, 3, 4, 4, requires_grad=True)
    first, last = descend(lambda: soft_miou(logits.softmax(1), true), logits)
    assert first > 0.5 and last < 0.05


def test_soft_miou_explains_wrong_shapes():
    with pytest.raises(ValueError, match="labels"):
        soft_miou(torch.rand(2, 3, 4), torch.zeros(2, 5))
