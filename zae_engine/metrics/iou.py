from typing import Union, Tuple

import numpy as np
import torch

from ..utils.decorators import np2torch, shape_check


@np2torch(dtype=torch.int, keywords=True)
@shape_check(2)
def miou(img1: np.ndarray | torch.Tensor, img2: np.ndarray | torch.Tensor) -> torch.Tensor:
    """
    Compute the mean Intersection over Union (mIoU) of each sample.

    The mean covers the classes that occur in at least one of the two inputs, including class 0. Classes that are
    missing in both do not count.

    Parameters
    ----------
    img1 : Union[np.ndarray, torch.Tensor]
        Class labels of shape (batch, ...), or of a single sample with shape (length,).
    img2 : Union[np.ndarray, torch.Tensor]
        Class labels of the same shape.

    Returns
    -------
    torch.Tensor
        One score between 0 and 1 for each sample. Shape is (batch,), or (1,) for a single sample.

    Examples
    --------
    >>> import numpy as np
    >>> from zae_engine.metrics import miou
    >>> miou(np.array([0, 1, 1, 2, 2]), np.array([0, 1, 1, 2, 1]))
    tensor([0.7222])
    >>> miou(np.array([[0, 1], [0, 1]]), np.array([[0, 1], [1, 0]]))  # one score for each sample
    tensor([1., 0.])
    """
    if img1.dim() == 1:
        img1, img2 = img1.unsqueeze(0), img2.unsqueeze(0)
    img1, img2 = img1.flatten(1), img2.flatten(1)

    total = torch.zeros(len(img1), device=img1.device)
    present = torch.zeros(len(img1), device=img1.device)
    for label in torch.unique(torch.cat((img1, img2.to(img1.device)))):
        first, second = img1 == label, img2 == label
        union = (first | second).sum(-1)
        total += (first & second).sum(-1) / union.clamp(min=1)
        present += union > 0

    return total / present


@shape_check("img1", "img2")
def giou(
    img1: np.ndarray | torch.Tensor,
    img2: np.ndarray | torch.Tensor,
    iou: bool = False,
) -> Union[Tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
    """
    Compute the Generalized Intersection over Union (GIoU) of intervals, and optionally the Intersection over Union (IoU).

    The length of an interval is off - on. If off is the index of the last sample, add 1 to it. The result is
    differentiable with respect to floating-point tensors. IoU has no gradient for intervals that do not overlap,
    but GIoU has.

    Parameters
    ----------
    img1 : Union[np.ndarray, torch.Tensor]
        Intervals of shape (batch, 2) or (2,), as pairs of on and off with on <= off.
    img2 : Union[np.ndarray, torch.Tensor]
        Intervals of the same shape.
    iou : bool, optional
        If True, return both GIoU and IoU. Default is False.

    Returns
    -------
    Union[Tuple[torch.Tensor, torch.Tensor], torch.Tensor]
        The GIoU between -1 and 1, and optionally the IoU between 0 and 1. Shape is (batch,).

    Examples
    --------
    >>> img1 = np.array([[1, 4], [2, 5], [0, 1]])
    >>> img2 = np.array([[1, 3], [2, 6], [3, 4]])
    >>> giou(img1, img2)
    tensor([ 0.6667,  0.7500, -0.5000])
    >>> giou(img1, img2, iou=True)
    (tensor([ 0.6667,  0.7500, -0.5000]), tensor([0.6667, 0.7500, 0.0000]))
    """
    # Unsigned types cannot hold negative differences, and half precision is inexact.
    img1, img2 = (
        t.to(torch.promote_types(t.dtype, torch.float32)) if torch.is_floating_point(t) else t.long()
        for t in map(torch.as_tensor, (img1, img2))
    )
    if img1.dim() == 1:
        img1, img2 = img1.unsqueeze(0), img2.unsqueeze(0)

    on1, off1 = img1[:, 0], img1[:, 1]
    on2, off2 = img2[:, 0], img2[:, 1]
    intersection = (torch.min(off1, off2) - torch.max(on1, on2)).clamp(min=0)
    union = (off1 - on1) + (off2 - on2) - intersection
    hull = torch.max(off1, off2) - torch.min(on1, on2)

    # Empty intervals have a length of 0.
    overlap = intersection / torch.where(union > 0, union, 1)
    generalized = overlap - (hull - union) / torch.where(hull > 0, hull, 1)
    return (generalized, overlap) if iou else generalized
