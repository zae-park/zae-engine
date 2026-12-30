from typing import Union

import numpy as np
import torch

from ..metrics import giou as _giou, miou as _miou
from ..utils.decorators import shape_check


@shape_check(2)
def mIoU(pred: torch.Tensor, true: torch.Tensor):
    """
    Compute mean Intersection over Union (mIoU) using the given predicted and true labels.

    This is a score of labels: higher is better, and it has no gradient. To train a model, use `soft_miou`.

    Parameters
    ----------
    pred : torch.Tensor
        Predicted labels tensor. Elements must be of type int or bool.
    true : torch.Tensor
        True labels tensor. Elements must be of type int or bool.

    Returns
    -------
    torch.Tensor
        The mean of the scores of all samples. See `zae_engine.metrics.miou`.

    Examples
    --------
    >>> import torch
    >>> from zae_engine.loss import mIoU
    >>> mIoU(torch.tensor([[0, 1, 1, 1]]), torch.tensor([[0, 0, 1, 1]]))
    tensor(0.5833)
    """
    score = _miou(img1=pred, img2=true)
    return torch.mean(score)


def soft_miou(prob: torch.Tensor, true: torch.Tensor) -> torch.Tensor:
    """
    Compute a differentiable mean IoU loss (soft Jaccard loss) from probabilities.

    Parameters
    ----------
    prob : torch.Tensor
        Probabilities of shape (batch, classes, ...), such as the softmax of logits.
    true : torch.Tensor
        Class labels of shape (batch, ...), from 0 to classes - 1.

    Returns
    -------
    torch.Tensor
        1 - IoU, averaged over the classes that occur in the labels of a sample, and then over the samples.
        0 is a perfect prediction.

    Examples
    --------
    >>> import torch
    >>> from zae_engine.loss import soft_miou
    >>> true = torch.tensor([[0, 0, 1, 1]])
    >>> logits = torch.tensor([[[3.0, 3.0, -3.0, -3.0], [-3.0, -3.0, 3.0, 3.0]]], requires_grad=True)
    >>> loss = soft_miou(logits.softmax(1), true)
    >>> loss.backward()
    >>> round(loss.item(), 3)
    0.005
    """
    if prob.dim() < 2 or true.shape != prob.shape[:1] + prob.shape[2:]:
        raise ValueError(
            f"Expected probabilities (batch, classes, ...) and labels (batch, ...), but received {tuple(prob.shape)} "
            f"and {tuple(true.shape)}."
        )
    hot = torch.nn.functional.one_hot(true.long(), prob.shape[1]).movedim(-1, 1)
    # Sums over many values exceed the range of half precision.
    prob = prob.to(torch.promote_types(prob.dtype, torch.float32))
    prob, hot = (t.reshape(*prob.shape[:2], -1) for t in (prob, hot.to(prob.dtype)))
    intersection = (prob * hot).sum(-1)
    union = (prob + hot).sum(-1) - intersection
    present = hot.sum(-1) > 0
    score = torch.where(present, intersection / torch.where(present, union, 1), 0).sum(-1) / present.sum(-1)
    return 1 - score.mean()


@shape_check(2)
def IoU(pred: Union[np.ndarray, torch.Tensor], true: Union[np.ndarray, torch.Tensor]):
    """
    Compute the Intersection over Union (IoU) loss of intervals.

    It has no gradient for intervals that do not overlap. In that case, use `GIoU`.

    Parameters
    ----------
    pred : Union[np.ndarray, torch.Tensor]
        Predicted intervals of shape (batch, 2), as pairs of on and off.
    true : Union[np.ndarray, torch.Tensor]
        True intervals of the same shape.

    Returns
    -------
    torch.Tensor
        The mean of 1 - IoU. 0 is a perfect prediction.

    Examples
    --------
    >>> import torch
    >>> from zae_engine.loss import IoU
    >>> pred, true = torch.tensor([[0.0, 10.0]]), torch.tensor([[5.0, 15.0]])  # one start and end for each sample
    >>> IoU(pred, true)
    tensor(0.6667)
    """
    _, iou = _giou(img1=pred, img2=true, iou=True)
    return torch.mean(1 - iou)


@shape_check(2)
def GIoU(true_onoff: Union[np.ndarray, torch.Tensor], pred_onoff: Union[np.ndarray, torch.Tensor]):
    """
    Compute the Generalized Intersection over Union (GIoU) loss of intervals.

    See https://arxiv.org/abs/1902.09630v2 for details on GIoU. Floating-point predictions get a gradient.

    Parameters
    ----------
    true_onoff : Union[np.ndarray, torch.Tensor]
        True intervals of shape (batch, 2), as pairs of on and off.
    pred_onoff : Union[np.ndarray, torch.Tensor]
        Predicted intervals of the same shape.

    Returns
    -------
    torch.Tensor
        The mean of 1 - GIoU, between 0 and 2. 0 is a perfect prediction.

    Examples
    --------
    >>> import torch
    >>> from zae_engine.loss import GIoU
    >>> true = torch.tensor([[0.0, 10.0]])
    >>> pred = torch.tensor([[20.0, 30.0]], requires_grad=True)
    >>> loss = GIoU(true, pred).mean()
    >>> loss.backward()
    >>> pred.grad.abs().sum() > 0  # also without an overlap
    tensor(True)
    """
    return torch.mean(1 - _giou(img1=true_onoff, img2=pred_onoff))
